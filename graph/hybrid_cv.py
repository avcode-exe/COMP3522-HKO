"""Two pieces the proposal promised and the first pass left out.

1. GraphSAGE -> XGBoost hybrid (proposal section 3.3). The temporal GraphSAGE
   node embedding (32 numbers per station-hour, learned from the neighbourhood
   history) is appended to the tabular columns and XGBoost is refit. This is
   the third arm of the interim-report test: own columns vs hand-written graph
   columns vs learned graph embedding.

2. Rolling-origin cross-validation. The headline numbers use one split (train
   before 2024-07, validation 2024 H2, test 2025). Here every model is refit
   on three expanding windows and scored on three disjoint six-month blocks,
   so a ranking that only holds on one block shows up.
"""

import numpy as np
import pandas as pd

from graph.baselines import _apply_impute, _fit_logistic, _fit_xgb, _predict_cube, _station_and_territory
from graph.common import LEADS, pr_auc, rare_event_metrics, save_table, tune_threshold
from graph.graph_level import GRAPH_FEATURES, _calendar_cols, _target_hour_offset, graph_feature_matrix, graph_targets
from graph.panel import feature_cube, row_nanmax, shift_back, shift_forward

FOLDS = (
    ("F1", "2024-01-01", "2024-07-01", "2025-01-01"),
    ("F2", "2024-07-01", "2025-01-01", "2025-07-01"),
    ("F3", "2025-01-01", "2025-07-01", "2026-01-01"),
)


# --------------------------------------------------------------------------- hybrid


def run_hybrid(panel, emb):
    rows = []
    times = panel["times"]
    for lead in LEADS:
        for use_neighbors, base in ((False, "own"), (True, "graph")):
            x, y = feature_cube(panel["rain"], panel["observed"], panel["adj"], times, lead,
                                om=panel["om"], use_neighbors=use_neighbors, label=panel["amber"])
            xe = np.concatenate([x, emb.astype(float)], axis=-1)
            from graph.common import split_names

            sel = (split_names(times) == "train")[:, None] & np.isfinite(y) & np.isfinite(emb[:, :, 0])
            model = _fit_xgb(xe[sel], y[sel].astype(int))
            prob = _predict_cube(model, xe, None)
            prob = np.where(np.isfinite(emb[:, :, 0]), prob, np.nan)
            _station_and_territory(rows, panel, prob, y, "station_amber", lead, "graphsage_xgboost",
                                   base + "+embedding")
    frame = pd.DataFrame(rows)
    save_table(frame, "hybrid_metrics.csv")
    return frame


# --------------------------------------------------------------------------- rolling-origin CV


def _masks(times, val_start, eval_start, eval_end):
    t = pd.DatetimeIndex(times)
    return t < val_start, (t >= val_start) & (t < eval_start), (t >= eval_start) & (t < eval_end)


def _score(y, s, tr_val, ev, threshold=None):
    ok = np.isfinite(y) & np.isfinite(s)
    if threshold is None:
        threshold, _ = tune_threshold(y[ok & tr_val], s[ok & tr_val])
    sel = ok & ev
    m = rare_event_metrics(y[sel].astype(int), (s[sel] >= threshold).astype(int))
    m["PR_AUC"] = pr_auc(y[sel], s[sel])
    return m


def run_cv(panel, node_df):
    times = panel["times"]
    rows = []
    terr = panel["territory"]["any_station_amber"]
    gfeat = graph_feature_matrix(panel, node_df)
    targets = graph_targets(panel)
    for fold, val_start, eval_start, eval_end in FOLDS:
        tr_t, va_t, ev_t = _masks(times, val_start, eval_start, eval_end)

        def rec(level, target, lead, model, features, m):
            r = {"fold": fold, "eval_start": eval_start, "eval_end": eval_end, "level": level,
                 "target": target, "lead_h": lead, "model": model, "features": features}
            r.update(m)
            rows.append(r)
            print("CV", fold, level, target, lead, model, features, "CSI", round(m["CSI"], 3), flush=True)

        # Node level and its max-pool graph readout.
        for lead in LEADS:
            y_terr = shift_forward(terr, lead)
            y_node = shift_forward(panel["amber"], lead)
            current = np.where(np.isfinite(panel["amber"]), panel["amber"], 0.0)
            rec("node", "station_amber", lead, "persistence", "own_flag",
                _score(y_node.ravel(), current.ravel(), np.repeat(va_t, y_node.shape[1]),
                       np.repeat(ev_t, y_node.shape[1]), threshold=0.5))
            rec("graph", "amber_{}h".format(lead), lead, "persistence", "territory_flag_now",
                _score(y_terr, np.nan_to_num(terr, nan=0.0), va_t, ev_t, threshold=0.5))
            for use_neighbors, features in ((False, "own"), (True, "graph")):
                x, y = feature_cube(panel["rain"], panel["observed"], panel["adj"], times, lead,
                                    om=panel["om"], use_neighbors=use_neighbors, label=panel["amber"])
                sel = tr_t[:, None] & np.isfinite(y)
                for model_name in ("logistic_regression", "xgboost"):
                    if model_name == "logistic_regression":
                        model, med = _fit_logistic(x[sel], y[sel].astype(int))
                        prob = _predict_cube(model, x, med)
                    else:
                        model = _fit_xgb(x[sel], y[sel].astype(int))
                        prob = _predict_cube(model, x, None)
                    n = y.shape[1]
                    rec("node", "station_amber", lead, model_name, features,
                        _score(y.ravel(), prob.ravel(), np.repeat(va_t, n), np.repeat(ev_t, n)))
                    rec("graph", "amber_{}h".format(lead), lead, model_name, features + "_maxpool",
                        _score(y_terr, row_nanmax(prob, axis=1), va_t, ev_t))

        # Graph level, direct models on pooled features.
        for name, y in targets.items():
            cal = _calendar_cols(times, _target_hour_offset(name))
            mat = np.column_stack([gfeat, cal])
            sel = tr_t & np.isfinite(y)
            if not name.startswith("amber_"):
                h = int(name.split("_")[1][:-1])
                pers = np.nan_to_num(shift_back(panel["warnings"][h], h), nan=0.0)
                rec("graph", name, h, "persistence", "warning_last_{}h".format(h),
                    _score(y, pers, va_t, ev_t, threshold=0.5))
            logit, med = _fit_logistic(mat[sel], y[sel].astype(int))
            rec("graph", name, _target_hour_offset(name), "logistic_regression", "direct",
                _score(y, logit.predict_proba(_apply_impute(mat, med))[:, 1], va_t, ev_t))
            xgbm = _fit_xgb(mat[sel], y[sel].astype(int))
            rec("graph", name, _target_hour_offset(name), "xgboost", "direct",
                _score(y, xgbm.predict_proba(mat)[:, 1], va_t, ev_t))
    frame = pd.DataFrame(rows)
    save_table(frame, "cv_rolling_origin.csv")
    return frame
