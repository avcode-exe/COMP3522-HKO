"""Write GRAPH_REPORT.md and the comparison against published proj_Tom metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from graph.common import FIG, GRAPH_DIR, SCORES, TAB, save_fig, save_table, setup_matplotlib

plt = setup_matplotlib()
REFERENCE = GRAPH_DIR / "reference_proj_tom_task3.csv"
REPORT = GRAPH_DIR / "GRAPH_REPORT.md"

TERRITORY_MODELS = [
    ("persistence", "own_flag", "persistence"),
    ("idw_neighbors", "neighbors_only", "IDW neighbors"),
    ("logistic_regression", "own", "logistic, own rain"),
    ("logistic_regression", "graph", "logistic, graph"),
    ("xgboost", "own", "XGBoost, own rain"),
    ("xgboost", "graph", "XGBoost, graph"),
    ("graphsage", "graph", "GraphSAGE"),
]


def _fmt(value, digits=3):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return ("{:." + str(digits) + "f}").format(float(value))


def _pick(frame, **query):
    hit = frame
    for key, value in query.items():
        hit = hit[hit[key] == value]
    return hit


def _csi(frame, model, features, target, lead, level, subset="all"):
    hit = _pick(frame, model=model, features=features, target=target, lead_h=lead, level=level, subset=subset)
    if hit.empty or "CSI" not in hit:
        return np.nan
    return float(hit["CSI"].iloc[0])


def _line(frame, model, features, target, lead, level, subset="all"):
    hit = _pick(frame, model=model, features=features, target=target, lead_h=lead, level=level, subset=subset)
    if hit.empty:
        return None
    return hit.iloc[0]


def combine_metrics():
    parts = []
    for name in ("baseline_metrics.csv", "gnn_metrics.csv"):
        path = TAB / name
        if path.exists():
            parts.append(pd.read_csv(path))
    if not parts:
        raise FileNotFoundError("no metric tables in " + str(TAB))
    frame = pd.concat(parts, ignore_index=True)
    save_table(frame, "graph_metrics.csv")
    ref = pd.read_csv(REFERENCE)
    ref["level"] = "territory"
    ref["subset"] = "all"
    ref["features"] = "territory_aggregate_fillna0"
    ref["source"] = "proj_Tom"
    ours = frame[(frame["level"] == "territory") & (frame["subset"] == "all")].copy()
    compared = pd.concat([ref, ours], ignore_index=True, sort=False)
    save_table(compared, "graph_vs_statistical.csv")
    return frame, ref


def _comparison_figures(frame):
    amber = frame[
        (frame["target"] == "any_station_amber")
        & (frame["level"] == "territory")
        & (frame["subset"] == "all")
    ]
    leads = [1, 3, 6]
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.11
    x = np.arange(len(leads))
    for i, (model, features, label) in enumerate(TERRITORY_MODELS):
        vals = [_csi(amber, model, features, "any_station_amber", lead, "territory") for lead in leads]
        ax.bar(x + (i - len(TERRITORY_MODELS) / 2) * width, vals, width=width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(["1 h", "3 h", "6 h"])
    ax.set_ylabel("test CSI")
    ax.set_title("Territory amber CSI by lead")
    ax.legend(fontsize=8, ncol=2)
    save_fig(fig, "csi_territory_amber_by_lead.png")
    plt.close(fig)

    station = frame[(frame["target"] == "station_amber") & (frame["lead_h"] == 1)]
    labels, all_csi, slice_csi = [], [], []
    for model, features, label in TERRITORY_MODELS:
        if model == "persistence":
            features_station = "own_flag"
        elif model == "idw_neighbors":
            features_station = "neighbors_only"
        else:
            features_station = features
        a = _csi(station, model, features_station, "station_amber", 1, "station", "all")
        b = _csi(station, model, features_station, "station_amber", 1, "station", "neighbor_wet_self_dry")
        if not np.isfinite(a) and not np.isfinite(b):
            continue
        labels.append(label)
        all_csi.append(a)
        slice_csi.append(b)
    fig, ax = plt.subplots(figsize=(10, 5))
    xpos = np.arange(len(labels))
    ax.bar(xpos - 0.18, all_csi, width=0.36, label="all QC=G station-hours")
    ax.bar(xpos + 0.18, slice_csi, width=0.36, label="self dry, neighbor >= 30 mm")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("test CSI")
    ax.set_title("Per-station amber, lead 1 hour")
    ax.legend()
    save_fig(fig, "csi_station_amber_lead1.png")
    plt.close(fig)

    score_path = SCORES / "scores.csv"
    if not score_path.exists():
        return
    scores = pd.read_csv(score_path)
    for lead in (1, 6):
        fig, ax = plt.subplots(figsize=(7, 5))
        sub = scores[(scores["target"] == "any_station_amber") & (scores["lead_h"] == lead) & (scores["level"] == "territory")]
        for model, features, label in TERRITORY_MODELS:
            # Score file does not store the feature set. Prefer graph over own when both exist
            # by plotting one series per model name; own-rain twins are separate model labels below.
            hit = sub[sub["model"] == model]
            if model in {"logistic_regression", "xgboost"}:
                continue
            if hit.empty:
                continue
            y = hit["y"].to_numpy()
            s = hit["score"].to_numpy()
            if y.min() == y.max():
                continue
            prec, rec, _ = precision_recall_curve(y, s)
            ax.plot(rec, prec, label=label)
        for model, label in (("logistic_regression", "logistic"), ("xgboost", "XGBoost")):
            hit = sub[sub["model"] == model]
            if hit.empty:
                continue
            # Last write for a model name is the graph twin (baselines fit own, then graph).
            last_block = hit.drop_duplicates("decision_time", keep="last")
            y = last_block["y"].to_numpy()
            s = last_block["score"].to_numpy()
            if len(y) == 0 or y.min() == y.max():
                continue
            prec, rec, _ = precision_recall_curve(y, s)
            ax.plot(rec, prec, label=label + ", graph")
        ax.set_xlabel("recall (POD)")
        ax.set_ylabel("precision (1 - FAR)")
        ax.set_title("Territory amber precision-recall, lead {} h".format(lead))
        ax.legend(fontsize=8)
        save_fig(fig, "pr_territory_amber_lead{}.png".format(lead))
        plt.close(fig)


def _metric_sentence(row):
    if row is None:
        return "not run"
    return "CSI {csi}, POD {pod}, FAR {far}, PR-AUC {ap} (base rate {br})".format(
        csi=_fmt(row["CSI"]),
        pod=_fmt(row["POD"]),
        far=_fmt(row["FAR"]),
        ap=_fmt(row["PR_AUC"]),
        br=_fmt(row["base_rate"], 4),
    )


def _family(name):
    name = str(name)
    if name.startswith("own_lag"):
        return "own rain lags"
    if name.startswith("neigh_mean"):
        return "neighbour mean"
    if name.startswith("neigh_max"):
        return "neighbour max"
    if name.startswith("om_"):
        return "Open-Meteo"
    return "calendar and QC"


def _shap_note():
    path = TAB / "shap_xgb_graph.csv"
    coef_path = TAB / "logistic_graph_coefficients.csv"
    if not path.exists():
        return "SHAP tables were not present when this report was written."
    shap_df = pd.read_csv(path)
    lines = [
        "Tree SHAP on the XGBoost model that uses graph columns. Values are mean absolute SHAP on a sample of 2025 test station-hours. A larger value means the column moves the amber score more.",
        "",
    ]
    for lead, grp in shap_df.groupby("lead_h"):
        totals = grp.groupby(grp["feature"].map(_family))["mean_abs_shap"].sum().sort_values(ascending=False)
        parts = ", ".join("{} {}".format(name, _fmt(val, 3)) for name, val in totals.items())
        top = grp.sort_values("mean_abs_shap", ascending=False).iloc[0]
        lines.append("Lead {} h: {} . Largest single column is {} ({}).".format(
            int(lead), parts, top["feature"], _fmt(top["mean_abs_shap"], 3)
        ))
    if coef_path.exists():
        coef = pd.read_csv(coef_path)
        lines.append("")
        lines.append("Logistic coefficients are on standardized columns, so their size can be compared inside one lead. Largest absolute coefficients:")
        for lead, grp in coef.groupby("lead_h"):
            top = grp.reindex(grp["coefficient"].abs().sort_values(ascending=False).index).head(3)
            bits = ", ".join("{} {}".format(r["feature"], _fmt(r["coefficient"], 3)) for _, r in top.iterrows())
            lines.append("- Lead {} h: {}".format(int(lead), bits))
    return "\n".join(lines)


def write_report():
    frame, ref = combine_metrics()
    _comparison_figures(frame)
    summary = pd.read_csv(TAB / "graph_summary.csv").iloc[0]
    moran = pd.read_csv(TAB / "moran_overall.csv")
    corr = pd.read_csv(TAB / "correlogram.csv")
    lag = pd.read_csv(TAB / "leadlag.csv").iloc[0]
    task1 = pd.read_csv(TAB / "task1_moran_by_lead.csv") if (TAB / "task1_moran_by_lead.csv").exists() else None
    rho = float(corr["spearman_rho_wet_vs_distance"].iloc[0])
    n_bins = int(corr["corr_when_either_wet"].notna().sum())
    decay = (
        "Mean correlation of wet station-pairs decreases across the {} distance bins that contain pairs "
        "(Spearman rho of those bin means is {}). That is a monotone pattern in a handful of bins, not a large-sample test."
        .format(n_bins, _fmt(rho))
        if np.isfinite(rho) and rho < -0.2
        else "Pairwise correlation on wet station-pairs does not show a clear decay with distance (Spearman rho {} over {} bins). The graph is still fit.".format(_fmt(rho), n_bins)
    )
    same = float(lag["corr_neighbor_same_hour"])
    lagged = float(lag["corr_neighbor_lag1"])
    if np.isfinite(same) and np.isfinite(lagged) and lagged < same:
        advection = (
            "Neighbor rain in the same hour (r = {}) is stronger than neighbor rain one hour earlier (r = {}). "
            "Co-occurring rain, not a one-hour delay between neighbors, is the main spatial signal."
        ).format(_fmt(same), _fmt(lagged))
    else:
        advection = (
            "Neighbor rain one hour earlier (r = {}) is at least as strong as same-hour neighbor rain (r = {})."
        ).format(_fmt(lagged), _fmt(same))

    def block(target, lead, level, subset="all"):
        lines = []
        specs = [
            ("persistence", "own_flag" if level == "station" else "own_flag"),
            ("idw_neighbors", "neighbors_only"),
            ("logistic_regression", "own"),
            ("logistic_regression", "graph"),
            ("xgboost", "own"),
            ("xgboost", "graph"),
            ("graphsage", "graph"),
        ]
        if level == "territory" and target == "warning_3h":
            specs[0] = ("persistence", "warning_lag3")
        for model, features in specs:
            if model == "persistence" and level == "territory" and target != "warning_3h":
                features = "own_flag"
            row = _line(frame, model, features, target, lead, level, subset)
            if row is None:
                continue
            lines.append("- {} / {}: {}".format(model, features, _metric_sentence(row)))
        return "\n".join(lines)

    def grab(model, features, target, lead, level, subset="all"):
        return _fmt(_csi(frame, model, features, target, lead, level, subset))

    reading = (
        "On the 2025 test year, 1-hour territory persistence CSI is {p1}. "
        "Inverse-distance neighbors reach {i1}. Logistic regression stays beside persistence "
        "(own {lo1}, graph {lg1}). GraphSAGE is lower at {g1}, and XGBoost is lower still "
        "(own {xo1}, graph {xg1}). "
        "At 3 hours, inverse-distance neighbors ({i3}) and GraphSAGE ({g3}) are above persistence ({p3}). "
        "Neighbor features raise logistic CSI from {lo3} to {lg3} and XGBoost from {xo3} to {xg3}. "
        "At 6 hours, persistence ({p6}), graph logistic ({lg6}), and GraphSAGE ({g6}) are close, "
        "and neighbor features still lift XGBoost from {xo6} to {xg6}. "
        "On stations that are under 30 mm while a neighbor is at or above 30 mm, persistence CSI is {sp} "
        "because that rule only copies the station's own flag. "
        "Neighbor features do not raise CSI above the no-neighbor twin on that slice "
        "(logistic {slg} versus {slo}, XGBoost {sxg} versus {sxo})."
    ).format(
        p1=grab("persistence", "own_flag", "any_station_amber", 1, "territory"),
        i1=grab("idw_neighbors", "neighbors_only", "any_station_amber", 1, "territory"),
        lo1=grab("logistic_regression", "own", "any_station_amber", 1, "territory"),
        lg1=grab("logistic_regression", "graph", "any_station_amber", 1, "territory"),
        g1=grab("graphsage", "graph", "any_station_amber", 1, "territory"),
        xo1=grab("xgboost", "own", "any_station_amber", 1, "territory"),
        xg1=grab("xgboost", "graph", "any_station_amber", 1, "territory"),
        i3=grab("idw_neighbors", "neighbors_only", "any_station_amber", 3, "territory"),
        g3=grab("graphsage", "graph", "any_station_amber", 3, "territory"),
        p3=grab("persistence", "own_flag", "any_station_amber", 3, "territory"),
        lo3=grab("logistic_regression", "own", "any_station_amber", 3, "territory"),
        lg3=grab("logistic_regression", "graph", "any_station_amber", 3, "territory"),
        xo3=grab("xgboost", "own", "any_station_amber", 3, "territory"),
        xg3=grab("xgboost", "graph", "any_station_amber", 3, "territory"),
        p6=grab("persistence", "own_flag", "any_station_amber", 6, "territory"),
        lg6=grab("logistic_regression", "graph", "any_station_amber", 6, "territory"),
        g6=grab("graphsage", "graph", "any_station_amber", 6, "territory"),
        xo6=grab("xgboost", "own", "any_station_amber", 6, "territory"),
        xg6=grab("xgboost", "graph", "any_station_amber", 6, "territory"),
        sp=grab("persistence", "own_flag", "station_amber", 1, "station", "neighbor_wet_self_dry"),
        slg=grab("logistic_regression", "graph", "station_amber", 1, "station", "neighbor_wet_self_dry"),
        slo=grab("logistic_regression", "own", "station_amber", 1, "station", "neighbor_wet_self_dry"),
        sxg=grab("xgboost", "graph", "station_amber", 1, "station", "neighbor_wet_self_dry"),
        sxo=grab("xgboost", "own", "station_amber", 1, "station", "neighbor_wet_self_dry"),
    )
    tom_amber = ref[(ref["target"] == "any_station_amber") & (ref["model"] == "persistence") & (ref["lead_h"] == 1)]
    tom_csi = float(tom_amber["CSI"].iloc[0]) if not tom_amber.empty else np.nan
    shap_note = _shap_note()
    moran_lines = "\n".join(
        "- {}: mean Moran's I {} (permutation p {}, n = {})".format(
            rec["subset"], _fmt(rec["mean_morans_i"]), _fmt(rec["permutation_p"]), int(rec["n_hours"])
        )
        for _, rec in moran.iterrows()
    )
    task1_lines = "No Task 1 table."
    task1_note = ""
    if task1 is not None and not task1.empty:
        task1_lines = "\n".join(
            "- lead {} day: Moran's I {} (p {}), mean |error| {} C, n = {} days".format(
                int(rec["lead_time_days"]), _fmt(rec["mean_morans_i"]), _fmt(rec["permutation_p"]),
                _fmt(rec["mean_abs_error_c"], 2), int(rec["n_days"]),
            )
            for _, rec in task1.iterrows()
        )
        task1_note = (
            "The forecast is one number for every station, so after demeaning Moran's I of the error equals Moran's I of the observations. "
            "Lead cannot move that statistic: it stays near {} while mean absolute error rises from {} C to {} C. "
            "The permutation p-value is one-sided for positive clustering, so p = 1 means these errors are not clustered on the graph. "
            "Negative I means linked stations tend to miss on opposite sides of the territory forecast. That is a stable station contrast, which a station intercept absorbs. "
            "The temperature analysis stays with that intercept."
        ).format(
            _fmt(float(task1["mean_morans_i"].mean())),
            _fmt(float(task1["mean_abs_error_c"].iloc[0]), 2),
            _fmt(float(task1["mean_abs_error_c"].iloc[-1]), 2),
        )
    text = """# Graph modeling report

Generated by `python -m graph.run_all` from the Hugging Face dataset `NotASI/COMP3522-HKO`. This branch does not merge `proj_Tom`. **Prediction level:** every model in this file is a node-level model (one probability per CoWIN station per hour). Rows marked `territory` are the max of those node probabilities, a fixed readout rather than a model trained for the territory. Trained graph-level models (all of Hong Kong as one graph) are in `GRAPH_LEVEL_REPORT.md` and `outputs/tables/graph_level_metrics.csv`. The statistical numbers cited below are the published test metrics in `analysis/outputs/tables/task3_all_metrics.csv` on that branch.

## Graph

CoWIN stations with hourly rainfall and coordinates form an undirected graph. Edges are mutual 4-nearest neighbours, plus any pair closer than 8 km. Weights are a Gaussian kernel whose bandwidth is the median edge length ({sigma} km), fixed from geography before any rainfall model is fit. {components}. Stations dropped for missing coordinates: {dropped}.

- Nodes: {nodes} (of {hourly} hourly stations)
- Edges: {edges}
- Median / max degree: {med_deg} / {max_deg}
- Agreement of derived station amber (QC = G and rain >= 30 mm) with published `any_station_amber`: {agree} on {n_agree} hours

{decay}

{advection}

Moran's I (permutation p-values use 200 sampled hours and 99 station shuffles; the mean itself uses every eligible hour):

{moran_lines}

CEDD's 90 daily gauges are a second map and correlogram only. Daily totals cannot reproduce the hourly 30 / 50 / 70 mm rules, so they are not a second predictor.

## Evaluation contract

Decision times split as train before 2024-07-01, validation from 2024-07-01 until 2025-01-01, and test from 2025-01-01. Thresholds for scored models are chosen on validation CSI over alert rates 0.5% to 50%. Persistence keeps the raw 0/1 flag (threshold 0.5). Test metrics are POD, FAR, CSI, ETS, and PR-AUC.

Features at hour t use rainfall and Open-Meteo at or before t. The amber label is the station state at t+lead. Calendar fields use the target hour. QC flags other than G stay missing. They are not filled with zero rain. `proj_Tom` filled the collapsed territory series with zero, so the CSI comparison is not a pure architecture contest. Open-Meteo is a nearest-station covariate, not the label. Logistic regression uses liblinear (L2, tolerance 1e-4, at most 500 iterations). The station-hour design matrix is a few hundred thousand rows, and this solver reaches a usable fit without the saga run that was still moving after 2,000 steps. The penalty and class weighting match the territory logistic models.

Published `proj_Tom` 1-hour territory amber persistence CSI is {tom_csi}. That is the number a graph model has to live next to, not a claim that the two pipelines saw identical rows.

## Pre-registered comparisons

### Territory amber

Lead 1 hour:

{amber1}

Lead 3 hours:

{amber3}

Lead 6 hours:

{amber6}

### Per-station amber, lead 1 hour

All QC=G station-hours:

{station_all}

Stations that are under 30 mm while a neighbor is at or above 30 mm (threshold taken from the full validation set, not retuned on this slice):

{station_slice}

### Official warning issued within 3 hours

{warning}

Red and black at lead 1 hour are secondary. They use the same station models (persistence, IDW, XGBoost) without a separate architecture search. Full rows are in `outputs/tables/graph_metrics.csv`.

## Task 1 spatial forecast error

The 9-day forecast is one territory-wide max temperature. The node value is that forecast minus the station's observed daily max. Because the forecast is constant across stations, Moran's I of the error on a day equals Moran's I of the observed maxima, so that statistic cannot change with lead. Coordinates in `hko/stations.csv` are marked `coordinates_verified=FALSE`, so this is a dependence check on the station-intercept model. Positive Moran's I would mean linked stations share the same forecast error. The `proj_Tom` mixed model gives each station its own intercept and treats those intercepts as independent.

{task1_lines}

{task1_note}

## Reading the result

{reading}

A higher CSI for `features=graph` than `features=own`, at the same model family, is the graph effect. The slice above is the case persistence cannot see.

## Which columns move the score

{shap_note}

The GraphSAGE–XGBoost hybrid is now fit (`graph/hybrid_cv.py`, `outputs/tables/hybrid_metrics.csv`). Appending the 32-dimensional GraphSAGE node embedding to own or graph columns does not beat XGBoost on graph columns at any lead.

## Caveats

- CoWIN is a community and school network, not the HKO automatic weather station network. Labels use `label_basis=any_cowin_station_qc_G`. Cite CoWIN and Lam et al. (2021) with any public use of these labels.
- The known CoWIN gap 2024-04-17 02:00–07:00 stays missing.
- GraphSAGE positive-class weights are capped at 100. Early stopping uses the average of validation PR-AUC for lead-1 station amber and for the 3-hour warning.
- HKO temperature coordinates are approximate. Do not treat the Task 1 map as a surveyed network.
- Leads are 1, 3, 6 and 12 hours; this summary lists 1, 3 and 6. The 12-hour rows and the 6- and 12-hour warning targets are in `outputs/tables/graph_metrics.csv`. Rolling-origin cross-validation over three half-years is in `outputs/tables/cv_rolling_origin.csv`.
""".format(
        sigma=_fmt(summary["sigma_km"], 2),
        components=(
            "1 connected component"
            if int(summary["n_components"]) == 1
            else "{} connected components".format(int(summary["n_components"]))
        ),
        dropped=summary["dropped_station_ids"] if str(summary["dropped_station_ids"]) not in {"", "nan"} else "none",
        nodes=int(summary["n_nodes"]),
        hourly=int(summary["n_hourly_stations"]),
        edges=int(summary["n_edges"]),
        med_deg=_fmt(summary["median_degree"], 1),
        max_deg=int(summary["max_degree"]),
        agree=_fmt(summary.get("label_agreement_amber", np.nan), 4),
        n_agree=int(summary["n_label_hours_compared"]) if "n_label_hours_compared" in summary and np.isfinite(summary["n_label_hours_compared"]) else 0,
        decay=decay,
        advection=advection,
        moran_lines=moran_lines,
        tom_csi=_fmt(tom_csi),
        amber1=block("any_station_amber", 1, "territory"),
        amber3=block("any_station_amber", 3, "territory"),
        amber6=block("any_station_amber", 6, "territory"),
        station_all=block("station_amber", 1, "station", "all"),
        station_slice=block("station_amber", 1, "station", "neighbor_wet_self_dry"),
        warning=block("warning_3h", 0, "territory"),
        task1_lines=task1_lines,
        task1_note=task1_note,
        reading=reading,
        shap_note=shap_note,
    )
    REPORT.write_text(text, encoding="utf-8")
    print("wrote", REPORT)
    return REPORT
