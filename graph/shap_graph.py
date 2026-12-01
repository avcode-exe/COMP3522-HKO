"""SHAP for the XGBoost graph-column model, plus logistic graph coefficients.

Leads stay at 1, 3, and 6 hours. GraphSAGE is not retrained.
"""

import numpy as np
import pandas as pd

from graph.baselines import _fit_logistic, _fit_xgb, _rows
from graph.build_graph import build_cowin_graph
from graph.common import save_fig, save_table, setup_matplotlib
from graph.panel import build_panel, feature_cube, graph_feature_names

plt = setup_matplotlib()
SAMPLE = 4000


def _sample_rows(x, y, n, rng):
    if len(y) <= n:
        return x, y
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_pos = min(len(pos), max(1, n // 5))
    n_neg = min(len(neg), n - n_pos)
    take = np.concatenate([
        rng.choice(pos, n_pos, replace=False),
        rng.choice(neg, n_neg, replace=False),
    ])
    rng.shuffle(take)
    return x[take], y[take]


def _mean_abs_shap(model, x_sample):
    import xgboost as xgb

    booster = model.get_booster()
    contrib = booster.predict(xgb.DMatrix(x_sample), pred_contribs=True)
    return np.mean(np.abs(contrib[:, :-1]), axis=0)


def main():
    rng = np.random.default_rng(0)
    node_df, _, graph, _ = build_cowin_graph()
    panel = build_panel(node_df, graph["adj"])
    names = graph_feature_names(True)
    shap_rows = []
    coef_rows = []
    for lead in (1, 3, 6, 12):
        print("SHAP lead", lead, flush=True)
        x, y = feature_cube(
            panel["rain"], panel["observed"], panel["adj"], panel["times"],
            lead=lead, om=panel["om"], use_neighbors=True, label=panel["amber"],
        )
        xtr, ytr = _rows(x, y, panel["times"], "train")
        xte, yte = _rows(x, y, panel["times"], "test")
        print("  train", len(ytr), "test", len(yte), flush=True)
        model = _fit_xgb(xtr, ytr)
        sample, _ = _sample_rows(xte, yte, SAMPLE, rng)
        values = _mean_abs_shap(model, sample)
        for name, value in zip(names, values):
            shap_rows.append({
                "lead_h": lead,
                "feature": name,
                "mean_abs_shap": float(value),
                "n_sample": int(len(sample)),
            })
        logistic, med = _fit_logistic(xtr, ytr)
        coef = logistic.named_steps["logisticregression"].coef_.ravel()
        for name, value in zip(names, coef):
            coef_rows.append({"lead_h": lead, "feature": name, "coefficient": float(value)})
        print("  top", names[int(np.argmax(values))], round(float(values.max()), 4), flush=True)

    shap_df = pd.DataFrame(shap_rows)
    coef_df = pd.DataFrame(coef_rows)
    save_table(shap_df, "shap_xgb_graph.csv")
    save_table(coef_df, "logistic_graph_coefficients.csv")

    families = ["own rain lags", "neighbour mean", "neighbour max", "Open-Meteo", "calendar and QC"]

    def family(name):
        if name.startswith("own_lag"):
            return "own rain lags"
        if name.startswith("neigh_mean"):
            return "neighbour mean"
        if name.startswith("neigh_max"):
            return "neighbour max"
        if name.startswith("om_"):
            return "Open-Meteo"
        return "calendar and QC"

    shap_df["family"] = shap_df["feature"].map(family)
    grouped = shap_df.groupby(["lead_h", "family"])["mean_abs_shap"].sum().unstack("family")
    grouped = grouped.reindex(columns=families)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(grouped.index))
    width = 0.15
    colors = ["#1A2E4A", "#3D6B99", "#E8A013", "#6B8F71", "#94A3B8"]
    for i, (name, color) in enumerate(zip(families, colors)):
        ax.bar(x + (i - 2) * width, grouped[name].to_numpy(), width, label=name, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(["{} h".format(int(v)) for v in grouped.index])
    ax.set_xlabel("lead")
    ax.set_ylabel("sum of mean |SHAP|")
    ax.set_title("XGBoost graph columns")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "shap_xgb_graph.png")
    print("wrote SHAP tables", flush=True)


if __name__ == "__main__":
    main()
