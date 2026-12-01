"""Graph-level prediction layer: all of Hong Kong as one graph.

Every model in baselines.py and gnn.py is a NODE-level model. It scores one
station (node) at one hour: "will THIS station record >= 30 mm in the hour
ending t + lead?". The territory rows in those tables come from a fixed max
over node scores, which is a readout, not a model of the territory.

This module adds a GRAPH-level layer. The unit of prediction is one hour for
the whole CoWIN graph, and the targets are territory-wide:

* any_station_amber at t + lead (lead 1, 3, 6, 12 h): any station >= 30 mm.
* warning_Nh (N = 3, 6, 12): HKO issues a rainstorm warning within N hours.

Four ways of moving from nodes to the graph are compared:

1. Readout of node probabilities, no training: max, mean, top-3 mean and
   noisy-OR (1 - prod(1 - p_i)).
2. Direct graph model: pool the node FEATURES into one graph-level row
   (storm intensity, wet-cluster size on the graph, wet-edge share, centroid
   motion, Open-Meteo means, calendar) and fit logistic regression / XGBoost
   on the territory label. No node model is involved.
3. Stacked node-to-graph model: the direct features plus pooled
   out-of-fold node probabilities from the node logistic and XGBoost models.
   Train-period node probabilities are cross-fitted on three contiguous
   blocks so the graph model never sees in-sample node scores.
4. End-to-end graph classification: the temporal GraphSAGE encoder with a
   mean / max / attention pooling readout, trained directly on the seven
   graph-level labels.

Thresholds are tuned on validation CSI, the test year is 2025, and every
graph-level CSI gets a day-block bootstrap 95% interval.
"""

import copy

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components as cc
from torch import nn

from graph.baselines import _apply_impute, _fit_logistic, _fit_xgb, _impute_median, _predict_cube
from graph.common import (
    AMBER_MM,
    LEADS,
    SCORES,
    TAB,
    WARNING_HORIZONS,
    pairwise_haversine_km,
    pr_auc,
    rare_event_metrics,
    save_table,
    split_names,
    tune_threshold,
    wet_season,
)
from graph.gnn import HIST, TemporalGraphSAGE, _inputs, _windows
from graph.panel import feature_cube, row_nanmax, shift_back, shift_forward

WET_MM = 5.0
N_BOOT = 1000
TRAIN_BLOCKS = (("2023-01-01", "2023-07-01"), ("2023-07-01", "2024-01-01"), ("2024-01-01", "2024-07-01"))


# --------------------------------------------------------------------------- targets


def graph_targets(panel):
    """Seven graph-level labels aligned to decision time t."""
    out = {}
    terr = panel["territory"]["any_station_amber"]
    for lead in LEADS:
        out["amber_{}h".format(lead)] = shift_forward(terr, lead)
    for h in WARNING_HORIZONS:
        out["warning_{}h".format(h)] = np.asarray(panel["warnings"][h], dtype=float)
    return out


def _target_hour_offset(name):
    """Calendar features use the hour the target is about."""
    if name.startswith("amber_"):
        return int(name.split("_")[1][:-1])
    return 0


# --------------------------------------------------------------------------- features


def _nanmean_rows(arr):
    count = np.isfinite(arr).sum(axis=1)
    total = np.nansum(arr, axis=1)
    out = np.full(arr.shape[0], np.nan)
    ok = count > 0
    out[ok] = total[ok] / count[ok]
    return out


def _wet_structure(own, adj, lat, lon):
    """Per hour: largest wet cluster on the graph, wet-edge share, centroid."""
    t_len, n = own.shape
    edges = adj > 0
    ii, jj = np.where(np.triu(edges, 1))
    cluster = np.zeros(t_len)
    edge_share = np.full(t_len, np.nan)
    cen_lat = np.full(t_len, np.nan)
    cen_lon = np.full(t_len, np.nan)
    for t in range(t_len):
        row = own[t]
        obs = np.isfinite(row)
        wet = obs & (row >= WET_MM)
        both_obs = obs[ii] & obs[jj]
        if both_obs.any():
            edge_share[t] = float((wet[ii] & wet[jj] & both_obs).sum()) / float(both_obs.sum())
        if wet.sum() == 0:
            continue
        w_idx = np.flatnonzero(wet)
        if len(w_idx) == 1:
            cluster[t] = 1
        else:
            sub = edges[np.ix_(w_idx, w_idx)]
            _, labels = cc(csr_matrix(sub), directed=False)
            cluster[t] = np.bincount(labels).max()
        weights = row[w_idx]
        cen_lat[t] = float(np.average(lat[w_idx], weights=weights))
        cen_lon[t] = float(np.average(lon[w_idx], weights=weights))
    shift = np.full(t_len, 0.0)
    prev_lat, prev_lon = shift_back(cen_lat, 1), shift_back(cen_lon, 1)
    ok = np.isfinite(cen_lat) & np.isfinite(prev_lat)
    if ok.any():
        d = pairwise_haversine_km(np.concatenate([cen_lat[ok], prev_lat[ok]]),
                                  np.concatenate([cen_lon[ok], prev_lon[ok]]))
        k = int(ok.sum())
        shift[ok] = d[np.arange(k), k + np.arange(k)]
    return cluster, edge_share, shift


GRAPH_FEATURES = (
    ["max_rain_lag{}".format(l) for l in (0, 1, 3, 6, 12)]
    + ["mean_rain_lag{}".format(l) for l in (0, 1, 3)]
    + ["n_ge10_lag0", "n_ge20_lag0", "n_ge30_lag0", "n_ge10_lag1", "frac_observed", "max_rain_3h_sum",
       "wet_cluster_size", "wet_cluster_size_lag1", "wet_edge_share", "centroid_shift_km",
       "om_precip_mean", "om_precip_max", "om_rh_mean", "om_wind_mean", "om_pressure_d3_mean",
       "warning_issued_last3h", "warning_issued_last12h"]
)


def graph_feature_matrix(panel, node_df):
    """One row per hour for the whole graph. Only information at or before t."""
    rain, obs = panel["rain"], panel["observed"]
    own = np.where(obs, rain, np.nan)
    t_len = own.shape[0]
    cols = {}
    mx = row_nanmax(own, axis=1)
    mean = _nanmean_rows(own)
    for lag in (0, 1, 3, 6, 12):
        cols["max_rain_lag{}".format(lag)] = shift_back(mx, lag)
    for lag in (0, 1, 3):
        cols["mean_rain_lag{}".format(lag)] = shift_back(mean, lag)
    for thr, lag in ((10, 0), (20, 0), (30, 0), (10, 1)):
        count = (np.nan_to_num(own, nan=-1.0) >= thr).sum(axis=1).astype(float)
        count[~obs.any(axis=1)] = np.nan
        cols["n_ge{}_lag{}".format(thr, lag)] = shift_back(count, lag)
    cols["frac_observed"] = obs.mean(axis=1)
    sum3 = np.nansum(np.stack([shift_back(own, l) for l in (0, 1, 2)]), axis=0)
    cols["max_rain_3h_sum"] = sum3.max(axis=1)
    cluster, edge_share, shift = _wet_structure(
        own, panel["adj"], node_df["latitude"].to_numpy(float), node_df["longitude"].to_numpy(float)
    )
    cols["wet_cluster_size"] = cluster
    cols["wet_cluster_size_lag1"] = shift_back(cluster, 1)
    cols["wet_edge_share"] = edge_share
    cols["centroid_shift_km"] = shift
    om = panel["om"]
    cols["om_precip_mean"] = _nanmean_rows(om[:, :, 0])
    cols["om_precip_max"] = row_nanmax(om[:, :, 0], axis=1)
    cols["om_rh_mean"] = _nanmean_rows(om[:, :, 1])
    cols["om_wind_mean"] = _nanmean_rows(om[:, :, 2])
    cols["om_pressure_d3_mean"] = _nanmean_rows(om[:, :, 3])
    cols["warning_issued_last3h"] = np.nan_to_num(shift_back(panel["warnings"][3], 3), nan=0.0)
    cols["warning_issued_last12h"] = np.nan_to_num(shift_back(panel["warnings"][12], 12), nan=0.0)
    mat = np.column_stack([cols[name] for name in GRAPH_FEATURES]).astype(float)
    assert mat.shape == (t_len, len(GRAPH_FEATURES))
    return mat


def _calendar_cols(times, offset):
    times = pd.DatetimeIndex(times)
    t_len = len(times)
    target = np.minimum(np.arange(t_len) + offset, t_len - 1)
    clock = times[target]
    return np.column_stack([
        np.sin(2 * np.pi * clock.hour / 24.0),
        np.cos(2 * np.pi * clock.hour / 24.0),
        wet_season(clock.month).astype(float),
    ])


# --------------------------------------------------------------------------- node probabilities


def _block_masks(times):
    times = pd.DatetimeIndex(times)
    return [(times >= a) & (times < b) for a, b in TRAIN_BLOCKS]


def node_probability_cubes(panel):
    """Node P(amber at t+lead) for logistic and XGBoost graph-column models.

    Validation and test hours come from a model fit on the whole train period.
    Train hours are cross-fitted: each six-month block is scored by a model
    fit on the other two blocks.
    """
    times = panel["times"]
    names = split_names(times)
    blocks = _block_masks(times)
    cubes = {}
    for lead in LEADS:
        x, y = feature_cube(panel["rain"], panel["observed"], panel["adj"], times, lead,
                            om=panel["om"], use_neighbors=True, label=panel["amber"])
        for model_name in ("logistic", "xgboost"):
            prob = np.full(y.shape, np.nan)

            def fit_and_score(train_mask_t, score_mask_t):
                sel = train_mask_t[:, None] & np.isfinite(y)
                xtr, ytr = x[sel], y[sel].astype(int)
                if model_name == "logistic":
                    model, med = _fit_logistic(xtr, ytr)
                    p = _predict_cube(model, x[score_mask_t], med)
                else:
                    model = _fit_xgb(xtr, ytr)
                    p = _predict_cube(model, x[score_mask_t], None)
                prob[score_mask_t] = p

            train_t = names == "train"
            fit_and_score(train_t, names != "train")
            for k, block in enumerate(blocks):
                fit_and_score(train_t & ~block, block)
            cubes[(model_name, lead)] = prob
            print("node probabilities", model_name, "lead", lead, flush=True)
    return cubes


def readouts(prob, observed_now):
    """Pool node probabilities into one graph score per hour."""
    p = np.where(observed_now, prob, np.nan)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out = {}
    out["max"] = row_nanmax(p, axis=1)
    out["mean"] = _nanmean_rows(p)
    with np.errstate(invalid="ignore"):
        out["noisy_or"] = 1.0 - np.exp(np.nansum(np.log1p(-np.nan_to_num(p, nan=0.0)), axis=1))
    srt = -np.sort(-np.nan_to_num(p, nan=-1.0), axis=1)[:, :3]
    srt = np.where(srt < 0, np.nan, srt)
    out["top3_mean"] = _nanmean_rows(srt)
    none = ~observed_now.any(axis=1)
    for key in out:
        out[key][none] = np.nan
    return out


# --------------------------------------------------------------------------- scoring


def _day_blocks(times):
    return pd.DatetimeIndex(times).normalize().to_numpy()


def bootstrap_csi(y, pred, days, n_boot=N_BOOT, seed=0, baseline_pred=None):
    """Day-block bootstrap of CSI (and of CSI minus a baseline's CSI)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(days, return_inverse=True)
    k = len(uniq)
    h = np.bincount(inv, weights=(y == 1) & (pred == 1), minlength=k)
    m = np.bincount(inv, weights=(y == 1) & (pred == 0), minlength=k)
    f = np.bincount(inv, weights=(y == 0) & (pred == 1), minlength=k)
    if baseline_pred is not None:
        hb = np.bincount(inv, weights=(y == 1) & (baseline_pred == 1), minlength=k)
        mb = np.bincount(inv, weights=(y == 1) & (baseline_pred == 0), minlength=k)
        fb = np.bincount(inv, weights=(y == 0) & (baseline_pred == 1), minlength=k)
    csis, diffs = [], []
    for _ in range(n_boot):
        draw = rng.integers(0, k, k)
        H, M, F = h[draw].sum(), m[draw].sum(), f[draw].sum()
        c = H / (H + M + F) if (H + M + F) > 0 else np.nan
        csis.append(c)
        if baseline_pred is not None:
            Hb, Mb, Fb = hb[draw].sum(), mb[draw].sum(), fb[draw].sum()
            cb = Hb / (Hb + Mb + Fb) if (Hb + Mb + Fb) > 0 else np.nan
            diffs.append(c - cb)
    lo, hi = np.nanpercentile(csis, [2.5, 97.5])
    out = {"CSI_lo": float(lo), "CSI_hi": float(hi)}
    if baseline_pred is not None:
        dlo, dhi = np.nanpercentile(diffs, [2.5, 97.5])
        out.update({"dCSI_vs_persistence_lo": float(dlo), "dCSI_vs_persistence_hi": float(dhi),
                    "P_better_than_persistence": float(np.nanmean(np.asarray(diffs) > 0))})
    return out


class Scorer:
    def __init__(self, times, targets):
        self.times = pd.DatetimeIndex(times)
        self.names = split_names(times)
        self.days = _day_blocks(times)
        self.targets = targets
        self.rows = []
        self.persistence_pred = {}
        self.score_dump = []

    def add(self, target, approach, model, score, threshold=None):
        y = self.targets[target]
        ok = np.isfinite(y) & np.isfinite(score)
        va = ok & (self.names == "val")
        te = ok & (self.names == "test")
        if threshold is None:
            threshold, _ = tune_threshold(y[va], score[va])
        pred = (score[te] >= threshold).astype(int)
        yt = y[te].astype(int)
        metrics = rare_event_metrics(yt, pred)
        metrics["PR_AUC"] = pr_auc(yt, score[te])
        metrics["threshold"] = float(threshold)
        base = self.persistence_pred.get(target)
        base_pred = None
        if approach == "persistence":
            full = np.full(len(y), -1)
            full[te] = pred
            self.persistence_pred[target] = full
        elif base is not None:
            te = te & (base >= 0)
            base_pred = base[te]
        boot = bootstrap_csi(y[te].astype(int), (score[te] >= threshold).astype(int), self.days[te],
                             baseline_pred=base_pred)
        rec = {"target": target, "approach": approach, "model": model, "level": "graph"}
        rec.update(metrics)
        rec.update(boot)
        self.rows.append(rec)
        keep = np.isfinite(score) & (self.names != "train")
        self.score_dump.append(pd.DataFrame({
            "time": self.times[keep].astype(str),
            "y": y[keep],
            "score": score[keep],
            "target": target, "approach": approach, "model": model, "threshold": float(threshold),
        }))
        print("graph", target, approach, model, "CSI", round(metrics["CSI"], 3),
              "[{:.3f}, {:.3f}]".format(boot["CSI_lo"], boot["CSI_hi"]), flush=True)
        return metrics


# --------------------------------------------------------------------------- end-to-end GNN


class GraphLevelSAGE(nn.Module):
    """Temporal GraphSAGE encoder + graph readout (mean, max, attention)."""

    def __init__(self, in_dim, hidden, n_targets):
        super().__init__()
        self.encoder = TemporalGraphSAGE(in_dim, hidden, 1)
        self.gate = nn.Linear(hidden, 1)
        self.heads = nn.ModuleList([nn.Linear(hidden * 3 + 3, 1) for _ in range(n_targets)])

    def forward(self, x, obs, adj, cal):
        h = self.encoder.encode(x, obs, adj)  # [B, N, H]
        o = obs[:, -1, :]
        denom = o.sum(-1, keepdim=True).clamp(min=1.0)
        mean_pool = (h * o.unsqueeze(-1)).sum(1) / denom
        masked = torch.where(o.unsqueeze(-1) > 0, h, torch.full_like(h, -1.0e4))
        max_pool = masked.max(1).values
        none = o.sum(-1) == 0
        max_pool = torch.where(none.unsqueeze(-1), torch.zeros_like(max_pool), max_pool)
        g = self.gate(h).squeeze(-1).masked_fill(o == 0, -1.0e4)
        att = torch.softmax(g, dim=1)
        att_pool = (att.unsqueeze(-1) * h).sum(1)
        pooled = torch.cat([mean_pool, max_pool, att_pool], dim=-1)
        return torch.stack([head(torch.cat([pooled, cal[:, j, :]], -1)).squeeze(-1)
                            for j, head in enumerate(self.heads)], dim=-1)


def train_graph_gnn(panel, targets, target_names, hidden=32, max_epochs=20, patience=5, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    times = pd.DatetimeIndex(panel["times"])
    x = _inputs(panel)
    obs = panel["observed"].astype(np.float32)
    adj = torch.from_numpy(np.asarray(panel["adj"], dtype=np.float32))
    names = split_names(times)
    t = np.arange(len(times))
    elig = (t >= HIST - 1) & (t + max(LEADS) < len(times))
    idx = {s: t[elig & (names == s)] for s in ("train", "val", "test")}
    y_all = np.stack([targets[n] for n in target_names], axis=1).astype(np.float32)
    offs = [_target_hour_offset(n) for n in target_names]
    cal_all = np.stack([_calendar_cols(times, o) for o in offs], axis=1).astype(np.float32)
    pos_w = []
    for j in range(len(target_names)):
        yy = y_all[idx["train"], j]
        ok = np.isfinite(yy)
        p = float((yy[ok] == 1).sum())
        pos_w.append(min(100.0, float((yy[ok] == 0).sum()) / max(p, 1.0)))
    pos_w = torch.tensor(pos_w)
    model = GraphLevelSAGE(x.shape[-1], hidden, len(target_names))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    rng = np.random.default_rng(seed)

    def predict(index):
        out = np.full((len(times), len(target_names)), np.nan, dtype=np.float32)
        model.eval()
        with torch.no_grad():
            for s in range(0, len(index), 512):
                b = index[s:s + 512]
                logit = model(torch.from_numpy(_windows(x, b)), torch.from_numpy(_windows(obs, b)), adj,
                              torch.from_numpy(cal_all[b]))
                out[b] = torch.sigmoid(logit).numpy()
        return out

    best, best_auc, stale, hist = None, -np.inf, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(idx["train"])
        losses = []
        for s in range(0, len(order), 256):
            b = order[s:s + 256]
            yb = torch.from_numpy(y_all[b])
            mask = torch.isfinite(yb)
            logit = model(torch.from_numpy(_windows(x, b)), torch.from_numpy(_windows(obs, b)), adj,
                          torch.from_numpy(cal_all[b]))
            loss = 0.0
            for j in range(len(target_names)):
                m = mask[:, j]
                if m.any():
                    loss = loss + nn.functional.binary_cross_entropy_with_logits(
                        logit[m, j], yb[m, j], pos_weight=pos_w[j])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        pv = predict(idx["val"])
        aucs = []
        for j in range(len(target_names)):
            yy, ss = y_all[idx["val"], j], pv[idx["val"], j]
            ok = np.isfinite(yy) & np.isfinite(ss)
            aucs.append(pr_auc(yy[ok], ss[ok]))
        auc = float(np.nanmean(aucs))
        hist.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_mean_pr_auc": auc,
                     **{"val_pr_auc_" + n: a for n, a in zip(target_names, aucs)}})
        print("graph GNN epoch", epoch, "loss", round(hist[-1]["train_loss"], 3), "val PR-AUC", round(auc, 4), flush=True)
        if auc > best_auc:
            best_auc, best, stale = auc, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best)
    pred = predict(np.concatenate([idx["val"], idx["test"]]))
    return pred, pd.DataFrame(hist)


# --------------------------------------------------------------------------- main


def run_graph_level(panel, node_df):
    times = panel["times"]
    targets = graph_targets(panel)
    target_names = list(targets.keys())
    names = split_names(times)
    scorer = Scorer(times, targets)

    # 0. Persistence: the territory flag now / a warning issued in the last N hours.
    terr_now = np.nan_to_num(panel["territory"]["any_station_amber"], nan=0.0)
    for name in target_names:
        if name.startswith("amber_"):
            scorer.add(name, "persistence", "territory_flag_now", terr_now, threshold=0.5)
        else:
            h = int(name.split("_")[1][:-1])
            lagged = np.nan_to_num(shift_back(panel["warnings"][h], h), nan=0.0)
            scorer.add(name, "persistence", "warning_last_{}h".format(h), lagged, threshold=0.5)

    # 1. Readouts of node probabilities (no graph-level training).
    cubes = node_probability_cubes(panel)
    obs_now = panel["observed"]
    pooled_cols, pooled_names = [], []
    for (model_name, lead), prob in cubes.items():
        ro = readouts(prob, obs_now)
        for key, series in ro.items():
            pooled_cols.append(series)
            pooled_names.append("node_{}_lead{}_{}".format(model_name, lead, key))
        target = "amber_{}h".format(lead)
        for key, series in ro.items():
            scorer.add(target, "readout", "{}_{}".format(model_name, key), series)

    # 2. Direct graph model and 3. stacked node-to-graph model.
    gfeat = graph_feature_matrix(panel, node_df)
    pooled = np.column_stack(pooled_cols)
    save_table(pd.DataFrame(gfeat, columns=GRAPH_FEATURES).assign(time=pd.DatetimeIndex(times).astype(str)).iloc[::24],
               "graph_level_features_daily_sample.csv")
    importances = []
    for name in target_names:
        y = targets[name]
        cal = _calendar_cols(times, _target_hour_offset(name))
        for approach, mat, cols in (
            ("direct", np.column_stack([gfeat, cal]), GRAPH_FEATURES + ["hour_sin", "hour_cos", "wet"]),
            ("stacked", np.column_stack([gfeat, cal, pooled]), GRAPH_FEATURES + ["hour_sin", "hour_cos", "wet"] + pooled_names),
        ):
            tr = (names == "train") & np.isfinite(y)
            xtr, ytr = mat[tr], y[tr].astype(int)
            logit, med = _fit_logistic(xtr, ytr)
            s_log = logit.predict_proba(_apply_impute(mat, med))[:, 1]
            scorer.add(name, approach, "logistic_regression", s_log)
            xgbm = _fit_xgb(xtr, ytr)
            s_xgb = xgbm.predict_proba(mat)[:, 1]
            scorer.add(name, approach, "xgboost", s_xgb)
            gain = xgbm.get_booster().get_score(importance_type="gain")
            for k, v in gain.items():
                importances.append({"target": name, "approach": approach, "feature": cols[int(k[1:])], "gain": v})

    # 4. End-to-end graph classification.
    pred, hist = train_graph_gnn(panel, targets, target_names)
    save_table(hist, "graph_gnn_history.csv")
    for j, name in enumerate(target_names):
        scorer.add(name, "end_to_end", "graphsage_readout", pred[:, j].astype(float))

    frame = pd.DataFrame(scorer.rows)
    save_table(frame, "graph_level_metrics.csv")
    save_table(pd.DataFrame(importances), "graph_level_xgb_gain.csv")
    pd.concat(scorer.score_dump, ignore_index=True).to_csv(SCORES / "graph_level_scores.csv", index=False)
    np.savez_compressed(SCORES / "node_probabilities.npz",
                        **{"{}_lead{}".format(m, l): v.astype(np.float32) for (m, l), v in cubes.items()},
                        times=pd.DatetimeIndex(times).astype(str).to_numpy())
    return frame, cubes
