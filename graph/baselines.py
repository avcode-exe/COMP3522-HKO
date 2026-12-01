"""Persistence, inverse-distance neighbors, and graph-feature logistic / XGBoost."""

import numpy as np
import pandas as pd

from graph.common import (
    AMBER_MM,
    SCORES,
    pr_auc,
    rare_event_metrics,
    save_table,
    score_predictions,
    split_names,
)
from graph.panel import feature_cube, graph_feature_names, neighbor_stats, row_nanmax, shift_back, shift_forward


def _impute_median(x_train):
    med = np.nanmedian(x_train, axis=0)
    return np.where(np.isfinite(med), med, 0.0)


def _apply_impute(x, med):
    out = np.array(x, dtype=float, copy=True)
    bad = ~np.isfinite(out)
    out[bad] = np.take(med, np.where(bad)[1])
    return out


def _rows(x, y, times, split):
    sel_t = split_names(times) == split
    sel = sel_t[:, None] & np.isfinite(y)
    return x[sel], y[sel].astype(int)


def _one_d(y, score, times, split):
    sel = (split_names(times) == split) & np.isfinite(y) & np.isfinite(score)
    return y[sel].astype(int), score[sel]


def _record(rows, target, lead, level, subset, model, features, metrics):
    rec = {
        "target": target,
        "lead_h": lead,
        "level": level,
        "subset": subset,
        "model": model,
        "features": features,
        "source": "proj_graph",
    }
    rec.update(metrics)
    rows.append(rec)


def _dump_scores(times, y, score, model, target, lead, level):
    sel = (split_names(times) == "test") & np.isfinite(y) & np.isfinite(score)
    frame = pd.DataFrame({
        "decision_time": pd.DatetimeIndex(times[sel]).astype(str),
        "y": y[sel],
        "score": score[sel],
        "model": model,
        "target": target,
        "lead_h": lead,
        "level": level,
    })
    path = SCORES / "scores.csv"
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def _neighbor_trigger(panel, y):
    _, neigh_max = neighbor_stats(panel["rain"], panel["observed"], panel["adj"])
    self_dry = panel["observed"] & np.isfinite(panel["rain"]) & (panel["rain"] < AMBER_MM)
    neighbor_wet = np.isfinite(neigh_max) & (neigh_max >= AMBER_MM)
    return self_dry & neighbor_wet & np.isfinite(y)


def _subset_metrics(y, score, times, mask, threshold):
    sel = mask & (split_names(times)[:, None] == "test") & np.isfinite(y) & np.isfinite(score)
    if int(sel.sum()) == 0:
        return None
    pred = (score[sel] >= threshold).astype(int)
    metrics = rare_event_metrics(y[sel].astype(int), pred)
    metrics["PR_AUC"] = pr_auc(y[sel], score[sel])
    metrics["threshold"] = threshold
    return metrics


def _fit_logistic(xtr, ytr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    med = _impute_median(xtr)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=500, class_weight="balanced", C=1.0, random_state=0,
            solver="liblinear", tol=1e-4,
        ),
    )
    model.fit(_apply_impute(xtr, med), ytr)
    return model, med


def _fit_xgb(xtr, ytr):
    import xgboost as xgb

    n_pos = int((ytr == 1).sum())
    if n_pos < 1:
        n_pos = 1
    spw = float((ytr == 0).sum()) / float(n_pos)
    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=4,
        verbosity=0,
        random_state=0,
    )
    model.fit(xtr, ytr)
    return model


def _predict_cube(model, x, med=None):
    t_len, n, f = x.shape
    flat = x.reshape(t_len * n, f)
    if med is not None:
        flat = _apply_impute(flat, med)
    prob = model.predict_proba(flat)[:, 1]
    return prob.reshape(t_len, n)


def _station_and_territory(rows, panel, station_score, y_station, target, lead, model, features,
                           threshold=None, territory_score=None):
    times = panel["times"]
    val_t = split_names(times) == "val"
    test_t = split_names(times) == "test"
    val_sel = val_t[:, None] & np.isfinite(y_station) & np.isfinite(station_score)
    test_sel = test_t[:, None] & np.isfinite(y_station) & np.isfinite(station_score)
    if threshold is None:
        metrics = score_predictions(y_station[test_sel], station_score[test_sel], y_station[val_sel], station_score[val_sel])
    else:
        metrics = score_predictions(
            y_station[test_sel], station_score[test_sel], y_station[val_sel], station_score[val_sel], threshold=threshold
        )
    _record(rows, target, lead, "station", "all", model, features, metrics)
    if target == "station_amber" and lead == 1:
        subset = _subset_metrics(y_station, station_score, times, _neighbor_trigger(panel, y_station), metrics["threshold"])
        if subset is not None:
            _record(rows, target, lead, "station", "neighbor_wet_self_dry", model, features, subset)

    terr = panel["territory"]["any_station_" + target.split("_")[-1]]
    y_terr = shift_forward(terr, lead)
    score_terr = row_nanmax(station_score, axis=1) if territory_score is None else np.asarray(territory_score, dtype=float)
    yva, sva = _one_d(y_terr, score_terr, times, "val")
    yte, ste = _one_d(y_terr, score_terr, times, "test")
    if threshold is None:
        terr_metrics = score_predictions(yte, ste, yva, sva)
    else:
        terr_metrics = score_predictions(yte, ste, yva, sva, threshold=threshold)
    terr_name = "any_station_" + target.split("_")[-1]
    _record(rows, terr_name, lead, "territory", "all", model, features, terr_metrics)
    _dump_scores(times, y_terr, score_terr, model, terr_name, lead, "territory")
    print(model, features, target, "lead", lead,
          "station CSI", round(metrics["CSI"], 3), "territory CSI", round(terr_metrics["CSI"], 3))
    return metrics["threshold"]


def _persistence_and_idw(rows, panel, label, target, leads):
    times = panel["times"]
    neigh_mean, _ = neighbor_stats(panel["rain"], panel["observed"], panel["adj"])
    published = panel["territory"]["any_station_" + target.split("_")[-1]]
    published_now = np.where(np.isfinite(published), published, 0.0)
    for lead in leads:
        y = shift_forward(label, lead)
        current = np.where(np.isfinite(label), label, 0.0)
        _station_and_territory(
            rows, panel, current, y, target, lead, "persistence", "own_flag",
            threshold=0.5, territory_score=published_now,
        )
        _station_and_territory(rows, panel, neigh_mean, y, target, lead, "idw_neighbors", "neighbors_only")


def _supervised(rows, panel, label, target, leads, with_logistic):
    times = panel["times"]
    for lead in leads:
        for use_neighbors, features in ((False, "own"), (True, "graph")):
            x, y = feature_cube(
                panel["rain"], panel["observed"], panel["adj"], times, lead,
                om=panel["om"], use_neighbors=use_neighbors, label=label,
            )
            names = graph_feature_names(use_neighbors)
            if x.shape[-1] != len(names):
                raise RuntimeError("feature width {} != {}".format(x.shape[-1], len(names)))
            xtr, ytr = _rows(x, y, times, "train")
            print("fit", target, "lead", lead, features, "train rows", len(ytr), "pos", int(ytr.sum()))
            if with_logistic:
                logit, med = _fit_logistic(xtr, ytr)
                prob = _predict_cube(logit, x, med)
                _station_and_territory(rows, panel, prob, y, target, lead, "logistic_regression", features)
            xgb_model = _fit_xgb(xtr, ytr)
            prob = _predict_cube(xgb_model, x, med=None)
            _station_and_territory(rows, panel, prob, y, target, lead, "xgboost", features)


def _hour_matrix(panel, use_neighbors):
    rain = panel["rain"]
    obs = panel["observed"]
    mean, maximum = neighbor_stats(rain, obs, panel["adj"])
    own = np.where(obs, rain, np.nan)

    def nanmean_rows(arr):
        count = np.isfinite(arr).sum(axis=1)
        total = np.nansum(arr, axis=1)
        out = np.full(arr.shape[0], np.nan)
        ok = count > 0
        out[ok] = total[ok] / count[ok]
        return out

    cols = [shift_back(row_nanmax(own, axis=1), lag)[:, None] for lag in (0, 1, 3, 6, 12)]
    cols.append(nanmean_rows(own)[:, None])
    cols.append(obs.mean(axis=1)[:, None])
    if use_neighbors:
        for series in (row_nanmax(mean, axis=1), row_nanmax(maximum, axis=1)):
            for lag in (0, 1, 3, 6, 12):
                cols.append(shift_back(series, lag)[:, None])
    times = pd.DatetimeIndex(panel["times"])
    hour = times.hour.to_numpy()
    cols.append(np.sin(2 * np.pi * hour / 24.0)[:, None])
    cols.append(np.cos(2 * np.pi * hour / 24.0)[:, None])
    cols.append(wet_flag(times)[:, None])
    for f in range(panel["om"].shape[-1]):
        cols.append(nanmean_rows(panel["om"][:, :, f])[:, None])
    return np.concatenate(cols, axis=1)


def wet_flag(times):
    from graph.common import wet_season

    return wet_season(pd.DatetimeIndex(times).month).astype(float)


def _warning_models(rows, panel, horizon=3):
    """Graph-level target: does HKO issue a rainstorm warning within `horizon` hours?"""
    times = panel["times"]
    target = "warning_{}h".format(int(horizon))
    y = np.asarray(panel["warnings"][horizon], dtype=float)
    lagged = shift_back(y, horizon)
    pers = np.where(np.isfinite(lagged), lagged, 0.0)
    yva, sva = _one_d(y, pers, times, "val")
    yte, ste = _one_d(y, pers, times, "test")
    metrics = score_predictions(yte, ste, yva, sva, threshold=0.5)
    _record(rows, target, 0, "territory", "all", "persistence", "warning_lag{}".format(int(horizon)), metrics)
    _dump_scores(times, y, pers, "persistence", target, 0, "territory")
    print(target, "persistence CSI", round(metrics["CSI"], 3))

    for use_neighbors, features in ((False, "own"), (True, "graph")):
        x = _hour_matrix(panel, use_neighbors)
        y2 = y.copy()
        xtr, ytr = _rows(x[:, None, :], y2[:, None], times, "train")
        print("fit", target, features, "train rows", len(ytr), "pos", int(ytr.sum()))
        logit, med = _fit_logistic(xtr, ytr)
        xgb_model = _fit_xgb(xtr, ytr)
        for model_name, model, use_med in (
            ("logistic_regression", logit, med),
            ("xgboost", xgb_model, None),
        ):
            flat = x if use_med is None else _apply_impute(x, use_med)
            score = model.predict_proba(flat)[:, 1]
            yva, sva = _one_d(y2, score, times, "val")
            yte, ste = _one_d(y2, score, times, "test")
            metrics = score_predictions(yte, ste, yva, sva)
            _record(rows, target, 0, "territory", "all", model_name, features, metrics)
            _dump_scores(times, y2, score, model_name, target, 0, "territory")
            print(target, model_name, features, "CSI", round(metrics["CSI"], 3))


def run_baselines(panel):
    rows = []
    _persistence_and_idw(rows, panel, panel["amber"], "station_amber", (1, 3, 6, 12))
    _supervised(rows, panel, panel["amber"], "station_amber", (1, 3, 6, 12), with_logistic=True)
    _persistence_and_idw(rows, panel, panel["red"], "station_red", (1,))
    _supervised(rows, panel, panel["red"], "station_red", (1,), with_logistic=False)
    _persistence_and_idw(rows, panel, panel["black"], "station_black", (1,))
    _supervised(rows, panel, panel["black"], "station_black", (1,), with_logistic=False)
    for horizon in (3, 6, 12):
        _warning_models(rows, panel, horizon)
    frame = pd.DataFrame(rows)
    save_table(frame, "baseline_metrics.csv")
    return frame
