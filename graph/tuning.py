"""Hyperparameter search on the validation half-year (2024 H2), reported in full.

The selection criterion is validation PR-AUC (threshold-free). Test numbers are
printed for every configuration so a reader can see whether the choice made on
validation also holds on 2025, but they are never used to choose.

Run: python -m graph.tuning
"""

import itertools

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from graph.baselines import _apply_impute, _impute_median, _predict_cube
from graph.build_graph import build_cowin_graph
from graph.common import pr_auc, rare_event_metrics, save_table, split_names, tune_threshold
from graph.graph_level import _calendar_cols, _target_hour_offset, graph_feature_matrix, graph_targets
from graph.panel import build_panel, feature_cube, row_nanmax, shift_forward


def _xgb(depth, lr, n_est, spw_mode, ytr):
    ratio = float((ytr == 0).sum()) / max(1.0, float((ytr == 1).sum()))
    spw = {"full": ratio, "sqrt": float(np.sqrt(ratio)), "none": 1.0}[spw_mode]
    return xgb.XGBClassifier(n_estimators=n_est, max_depth=depth, learning_rate=lr, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
                             tree_method="hist", n_jobs=4, verbosity=0, random_state=0)


def _eval(y, s, names):
    ok = np.isfinite(y) & np.isfinite(s)
    va, te = ok & (names == "val"), ok & (names == "test")
    thr, val_csi = tune_threshold(y[va], s[va])
    m = rare_event_metrics(y[te].astype(int), (s[te] >= thr).astype(int))
    return {"val_PR_AUC": pr_auc(y[va], s[va]), "val_CSI": val_csi, "test_PR_AUC": pr_auc(y[te], s[te]),
            "test_CSI": m["CSI"], "test_POD": m["POD"], "test_FAR": m["FAR"]}


def main():
    node_df, _, graph, _ = build_cowin_graph()
    panel = build_panel(node_df, graph["adj"])
    times = panel["times"]
    names = split_names(times)
    rows = []

    # Node level: XGBoost and logistic regression on graph columns.
    for lead in (1, 3):
        x, y = feature_cube(panel["rain"], panel["observed"], panel["adj"], times, lead,
                            om=panel["om"], use_neighbors=True, label=panel["amber"])
        y_terr = shift_forward(panel["territory"]["any_station_amber"], lead)
        sel = (names == "train")[:, None] & np.isfinite(y)
        xtr, ytr = x[sel], y[sel].astype(int)
        n = y.shape[1]
        rep = np.repeat(names, n)
        for depth, spw_mode in itertools.product((3, 6), ("full", "sqrt")):
            model = _xgb(depth, 0.05, 400, spw_mode, ytr).fit(xtr, ytr)
            prob = _predict_cube(model, x, None)
            r = {"level": "node", "target": "station_amber", "lead_h": lead, "model": "xgboost",
                 "params": "depth={} lr=0.05 n=400 spw={}".format(depth, spw_mode)}
            r.update(_eval(y.ravel(), prob.ravel(), rep))
            terr = _eval(y_terr, row_nanmax(prob, axis=1), names)
            r["maxpool_test_CSI"] = terr["test_CSI"]
            r["maxpool_val_CSI"] = terr["val_CSI"]
            rows.append(r)
            print(r, flush=True)
        med = _impute_median(xtr)
        for c in (0.01, 0.1, 1.0, 10.0):
            model = make_pipeline(StandardScaler(), LogisticRegression(
                max_iter=500, class_weight="balanced", C=c, solver="liblinear", random_state=0))
            model.fit(_apply_impute(xtr, med), ytr)
            prob = _predict_cube(model, x, med)
            r = {"level": "node", "target": "station_amber", "lead_h": lead, "model": "logistic_regression",
                 "params": "C={}".format(c)}
            r.update(_eval(y.ravel(), prob.ravel(), rep))
            terr = _eval(y_terr, row_nanmax(prob, axis=1), names)
            r["maxpool_test_CSI"] = terr["test_CSI"]
            r["maxpool_val_CSI"] = terr["val_CSI"]
            rows.append(r)
            print(r, flush=True)

    # Graph level: direct XGBoost on pooled features.
    gfeat = graph_feature_matrix(panel, node_df)
    for name, y in graph_targets(panel).items():
        mat = np.column_stack([gfeat, _calendar_cols(times, _target_hour_offset(name))])
        sel = (names == "train") & np.isfinite(y)
        for depth, lr, n_est, spw_mode in itertools.product((2, 3, 4, 6), (0.03, 0.1), (200, 600), ("full", "sqrt")):
            model = _xgb(depth, lr, n_est, spw_mode, y[sel]).fit(mat[sel], y[sel].astype(int))
            r = {"level": "graph", "target": name, "lead_h": _target_hour_offset(name), "model": "xgboost",
                 "params": "depth={} lr={} n={} spw={}".format(depth, lr, n_est, spw_mode)}
            r.update(_eval(y, model.predict_proba(mat)[:, 1], names))
            rows.append(r)
        print("graph tuning", name, flush=True)
    frame = pd.DataFrame(rows)
    save_table(frame, "tuning_grid.csv")
    best = frame.loc[frame.groupby(["level", "target", "lead_h", "model"])["val_PR_AUC"].idxmax()]
    save_table(best, "tuning_selected.csv")


if __name__ == "__main__":
    main()
