"""Temporal GraphSAGE over the fixed CoWIN adjacency. No PyTorch Geometric."""

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from graph.baselines import _dump_scores, _one_d, _station_and_territory
from graph.common import LEADS, pr_auc, save_table, score_predictions, split_names, wet_season
from graph.panel import row_nanmax, shift_forward

HIST = 6
HIDDEN = 32
BATCH = 512
MAX_EPOCHS = 15
PATIENCE = 4
POS_CAP = 100.0


class TemporalGraphSAGE(nn.Module):
    def __init__(self, in_dim, hidden, n_leads):
        super().__init__()
        self.lin1 = nn.Linear(in_dim * 2, hidden)
        self.lin2 = nn.Linear(hidden * 2, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.heads = nn.ModuleList([nn.Linear(hidden + 3, 1) for _ in range(n_leads)])
        self.warn = nn.Linear(hidden * 2 + 3, 1)

    def encode(self, x, obs, adj):
        b, t, n, f = x.shape

        def aggregate(feat, obs_t):
            # feat [B, N, H], obs_t [B, N]. Missing nodes do not send a message.
            weights = adj.unsqueeze(0) * obs_t[:, None, :]
            denom = weights.sum(dim=-1).clamp(min=1e-6)
            neigh = torch.einsum("bij,bjh->bih", weights, feat) / denom.unsqueeze(-1)
            return neigh

        flat_x = x.reshape(b * t, n, f)
        flat_obs = obs.reshape(b * t, n)
        h = torch.relu(self.lin1(torch.cat([flat_x, aggregate(flat_x, flat_obs)], dim=-1)))
        h = torch.relu(self.lin2(torch.cat([h, aggregate(h, flat_obs)], dim=-1)))
        h = h.reshape(b, t, n, -1)
        seq = h.permute(0, 2, 1, 3).reshape(b * n, t, -1)
        out, _ = self.gru(seq)
        return out[:, -1, :].reshape(b, n, -1)

    def forward(self, x, obs, adj, cal_leads, cal_now):
        last = self.encode(x, obs, adj)
        logits = []
        for j, head in enumerate(self.heads):
            cal = cal_leads[:, j, :]
            inp = torch.cat([last, cal[:, None, :].expand(-1, last.size(1), -1)], dim=-1)
            logits.append(head(inp).squeeze(-1))
        logits = torch.stack(logits, dim=-1)
        obs_now = obs[:, -1, :]
        # A missing node must not win the max-pool. Float32's smallest finite
        # value overflows the linear warning head, so unobserved states are
        # dropped and an all-missing hour pools to zero.
        neg = torch.full_like(last, -1.0e4)
        masked = torch.where(obs_now.unsqueeze(-1) > 0, last, neg)
        max_pool = masked.max(dim=1).values
        none = obs_now.sum(dim=-1) == 0
        max_pool = torch.where(none.unsqueeze(-1), torch.zeros_like(max_pool), max_pool)
        denom = obs_now.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean_pool = (last * obs_now.unsqueeze(-1)).sum(dim=1) / denom
        warn = self.warn(torch.cat([mean_pool, max_pool, cal_now], dim=-1)).squeeze(-1)
        return logits, warn


def _inputs(panel):
    rain = panel["rain"]
    obs = panel["observed"]
    om = panel["om"]
    times = pd.DatetimeIndex(panel["times"])
    t_len, n = rain.shape
    log_rain = np.zeros((t_len, n), dtype=np.float32)
    good = obs & np.isfinite(rain) & (rain >= 0)
    log_rain[good] = np.log1p(rain[good]).astype(np.float32)
    hour = times.hour.to_numpy()
    month = times.month.to_numpy()
    ones = np.ones(n, dtype=np.float32)
    x = np.stack([
        log_rain,
        obs.astype(np.float32),
        (np.sin(2 * np.pi * hour / 24.0).astype(np.float32)[:, None] * ones),
        (np.cos(2 * np.pi * hour / 24.0).astype(np.float32)[:, None] * ones),
        (wet_season(month).astype(np.float32)[:, None] * ones),
        np.nan_to_num(np.log1p(np.clip(om[:, :, 0], a_min=0, a_max=None)), nan=0.0).astype(np.float32),
        np.nan_to_num(om[:, :, 1] / 100.0, nan=0.0).astype(np.float32),
        np.nan_to_num(om[:, :, 2] / 80.0, nan=0.0).astype(np.float32),
        np.nan_to_num(om[:, :, 3] / 10.0, nan=0.0).astype(np.float32),
    ], axis=-1)
    return x


def _eligible(times, split):
    names = split_names(times)
    t = np.arange(len(times))
    ok = (t >= HIST - 1) & (t + max(LEADS) < len(times)) & (names == split)
    return t[ok]


def _class_weight(y, mask):
    pos = float((mask & (y == 1)).sum())
    neg = float((mask & (y == 0)).sum())
    if pos <= 0:
        return 1.0
    return float(min(POS_CAP, neg / pos))


def _windows(arr, idx):
    sel = idx[:, None] + (np.arange(HIST) - (HIST - 1))
    return arr[sel]


def _calendar(times, idx, leads):
    times = pd.DatetimeIndex(times)
    cal = np.zeros((len(idx), len(leads), 3), dtype=np.float32)
    for j, lead in enumerate(leads):
        target = idx + lead
        clock = times[target]
        cal[:, j, 0] = np.sin(2 * np.pi * clock.hour / 24.0)
        cal[:, j, 1] = np.cos(2 * np.pi * clock.hour / 24.0)
        cal[:, j, 2] = wet_season(clock.month).astype(np.float32)
    now = times[idx]
    cal_now = np.stack([
        np.sin(2 * np.pi * now.hour / 24.0),
        np.cos(2 * np.pi * now.hour / 24.0),
        wet_season(now.month).astype(np.float32),
    ], axis=1).astype(np.float32)
    return cal, cal_now


def _batch_targets(amber, observed, warning, idx, leads):
    b, n = len(idx), amber.shape[1]
    y = np.zeros((b, n, len(leads)), dtype=np.float32)
    mask = np.zeros((b, n, len(leads)), dtype=bool)
    for j, lead in enumerate(leads):
        target = idx + lead
        y[:, :, j] = np.nan_to_num(amber[target], nan=0.0)
        mask[:, :, j] = observed[target]
    warn = np.nan_to_num(warning[idx], nan=0.0).astype(np.float32)
    warn_ok = np.isfinite(warning[idx])
    return y, mask, warn, warn_ok


def _bce(logit, target, mask, pos_weight):
    if int(mask.sum()) == 0:
        return logit.sum() * 0.0
    return nn.functional.binary_cross_entropy_with_logits(logit[mask], target[mask], pos_weight=pos_weight)


def _predict(model, x, obs, adj, times, idx, leads):
    t_len, n, _ = x.shape
    station = np.full((t_len, n, len(leads)), np.nan, dtype=np.float32)
    warn = np.full(t_len, np.nan, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(idx), BATCH):
            batch = idx[start:start + BATCH]
            xb = torch.from_numpy(_windows(x, batch))
            ob = torch.from_numpy(_windows(obs, batch))
            cal, cal_now = _calendar(times, batch, leads)
            logits, warn_logit = model(
                xb, ob, adj, torch.from_numpy(cal), torch.from_numpy(cal_now)
            )
            station[batch] = torch.sigmoid(logits).numpy()
            warn[batch] = torch.sigmoid(warn_logit).numpy()
    return station, warn


def node_embeddings(model, x, obs, adj, idx):
    """Last GRU state per node: a learned [T, N, HIDDEN] summary of the neighbourhood history."""
    t_len, n, _ = x.shape
    emb = np.full((t_len, n, HIDDEN), np.nan, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(idx), BATCH):
            batch = idx[start:start + BATCH]
            xb = torch.from_numpy(_windows(x, batch))
            ob = torch.from_numpy(_windows(obs, batch))
            emb[batch] = model.encode(xb, ob, adj).numpy()
    return emb


def _val_auc(station, warn, panel, idx):
    amber = panel["amber"]
    lead = LEADS[0]
    y = amber[idx + lead]
    score = station[idx, :, 0]
    obs = panel["observed"][idx + lead]
    ok = obs & np.isfinite(y) & np.isfinite(score)
    station_auc = pr_auc(y[ok], score[ok])
    yw = panel["warning_3h"][idx]
    sw = warn[idx]
    wok = np.isfinite(yw) & np.isfinite(sw)
    warn_auc = pr_auc(yw[wok], sw[wok])
    parts = [v for v in (station_auc, warn_auc) if np.isfinite(v)]
    return float(np.mean(parts)) if parts else np.nan, station_auc, warn_auc


def run_gnn(panel):
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(4)
    x = _inputs(panel)
    obs = panel["observed"].astype(np.float32)
    adj = torch.from_numpy(np.asarray(panel["adj"], dtype=np.float32))
    times = panel["times"]
    train_idx = _eligible(times, "train")
    val_idx = _eligible(times, "val")
    test_idx = _eligible(times, "test")
    weights = []
    for lead in LEADS:
        target = train_idx + lead
        weights.append(_class_weight(panel["amber"][target], panel["observed"][target]))
    weights.append(_class_weight(panel["warning_3h"][train_idx], np.isfinite(panel["warning_3h"][train_idx])))
    print("GraphSAGE pos weights", [round(w, 1) for w in weights])
    pw = [torch.tensor(w) for w in weights]

    model = TemporalGraphSAGE(x.shape[-1], HIDDEN, len(LEADS))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best_state, best_auc, stale = None, -np.inf, 0
    history = []
    rng = np.random.default_rng(0)
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = rng.permutation(train_idx)
        losses = []
        for start in range(0, len(order), BATCH):
            batch = order[start:start + BATCH]
            xb = torch.from_numpy(_windows(x, batch))
            ob = torch.from_numpy(_windows(obs, batch))
            y, mask, yw, wok = _batch_targets(panel["amber"], panel["observed"], panel["warning_3h"], batch, LEADS)
            cal, cal_now = _calendar(times, batch, LEADS)
            opt.zero_grad()
            logits, warn_logit = model(xb, ob, adj, torch.from_numpy(cal), torch.from_numpy(cal_now))
            loss = logits.sum() * 0.0
            for j in range(len(LEADS)):
                loss = loss + _bce(logits[:, :, j], torch.from_numpy(y[:, :, j]), torch.from_numpy(mask[:, :, j]), pw[j])
            loss = loss + _bce(warn_logit, torch.from_numpy(yw), torch.from_numpy(wok), pw[-1])
            if not torch.isfinite(loss):
                opt.zero_grad()
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        station, warn = _predict(model, x, obs, adj, times, val_idx, LEADS)
        auc, station_auc, warn_auc = _val_auc(station, warn, panel, val_idx)
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_pr_auc": auc,
            "val_station_lead1_pr_auc": station_auc,
            "val_warning_pr_auc": warn_auc,
        })
        print("epoch", epoch, "loss", round(history[-1]["train_loss"], 4), "val PR-AUC", auc)
        if np.isfinite(auc) and auc > best_auc:
            best_auc = auc
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                print("early stop at epoch", epoch)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    save_table(pd.DataFrame(history), "gnn_history.csv")

    both = np.concatenate([val_idx, test_idx])
    station, warn = _predict(model, x, obs, adj, times, both, LEADS)
    rows = []
    for j, lead in enumerate(LEADS):
        # Territory readout uses only stations that are QC=G at the target hour.
        future_obs = shift_forward(panel["observed"].astype(float), lead) == 1
        prob = station[:, :, j].astype(float)
        prob = np.where(future_obs, prob, np.nan)
        y = shift_forward(panel["amber"], lead)
        _station_and_territory(rows, panel, prob, y, "station_amber", lead, "graphsage", "graph")
    y_warn = np.asarray(panel["warning_3h"], dtype=float)
    yva, sva = _one_d(y_warn, warn, times, "val")
    yte, ste = _one_d(y_warn, warn, times, "test")
    metrics = score_predictions(yte, ste, yva, sva)
    rows.append({
        "target": "warning_3h",
        "lead_h": 0,
        "level": "territory",
        "subset": "all",
        "model": "graphsage",
        "features": "graph",
        "source": "proj_graph",
        **metrics,
    })
    _dump_scores(times, y_warn, warn, "graphsage", "warning_3h", 0, "territory")
    print("GraphSAGE warning CSI", round(metrics["CSI"], 3))
    frame = pd.DataFrame(rows)
    save_table(frame, "gnn_metrics.csv")
    every = np.concatenate([train_idx, val_idx, test_idx])
    emb = node_embeddings(model, x, obs, adj, every)
    return frame, emb
