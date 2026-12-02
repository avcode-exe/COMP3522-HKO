import numpy as np
import pandas as pd
from common_analysis import (OUT, SEED, as_hkt, load, rare_event_metrics, save_fig, save_table,
                             setup_matplotlib, wet_season)

plt = setup_matplotlib()
IDX = pd.date_range("2023-01-01", "2025-12-31 23:00", freq="h")


def _cowin_hourly():
    cow = load("cowin/cowin_hourly_rainfall.parquet")
    cow = cow[cow["qcscore"] == "G"].copy()
    cow["t"] = as_hkt(cow["obs_time_hkt"])
    cow["rain"] = pd.to_numeric(cow["rain_mm_1h"], errors="coerce")
    g = cow.groupby("t")
    agg = g["rain"].agg(cw_max="max", cw_mean="mean", cw_sum="sum", cw_n="count")
    for thr in (1, 5, 10, 20, 30):
        agg["cw_ge{}".format(thr)] = g["rain"].apply(lambda s, t=thr: int((s >= t).sum()))
    return agg.reindex(IDX).fillna(0.0)


def _om_hourly():
    om = load("open_meteo/om_historical_weather_hourly.parquet")
    om["t"] = as_hkt(om["time_hkt"])
    cols = ["precipitation", "temperature_2m", "relative_humidity_2m", "cloud_cover", "wind_speed_10m", "surface_pressure"]
    return om.groupby("t")[cols].mean().reindex(IDX)


def build_hourly():
    df = pd.DataFrame(index=IDX)
    lab = load("cowin/cowin_labels_rainstorm_hourly.csv")
    lab["t"] = as_hkt(lab["hour_end_hkt"])
    lab = lab.set_index("t")[["any_station_amber", "any_station_red", "any_station_black"]].reindex(IDX)
    df = df.join(lab.astype("float"))
    df = df.join(_cowin_hourly())
    df = df.join(_om_hourly())

    df["hour"] = IDX.hour
    df["month"] = IDX.month
    df["doy"] = IDX.dayofyear
    df["wet"] = wet_season(pd.Series(IDX.month, index=IDX)).astype(int)

    # rainfall lags / rolling maxima / sums (past-only)
    for base in ["cw_max", "cw_sum", "precipitation"]:
        for lag in (1, 2, 3, 6, 12, 24):
            df["{}_lag{}".format(base, lag)] = df[base].shift(lag)
        for win in (3, 6, 12, 24):
            df["{}_max{}".format(base, win)] = df[base].rolling(win, min_periods=1).max()
            df["{}_sum{}".format(base, win)] = df[base].rolling(win, min_periods=1).sum()
    # pressure tendency (falling pressure precedes storms)
    df["pressure_d1"] = df["surface_pressure"].diff(1)
    df["pressure_d3"] = df["surface_pressure"].diff(3)
    df["rh_d3"] = df["relative_humidity_2m"].diff(3)
    df["temp_d3"] = df["temperature_2m"].diff(3)
    df = df.rename(columns={"temperature_2m": "om_temp", "relative_humidity_2m": "om_rh",
                            "cloud_cover": "om_cloud", "wind_speed_10m": "om_wind",
                            "surface_pressure": "om_pressure", "precipitation": "om_precip"})
    return df


def feature_columns(df):
    exclude = {"any_station_amber", "any_station_red", "any_station_black"}
    return [c for c in df.columns if c not in exclude]


def split(df):
    train = df[df.index < "2024-07-01"]
    val = df[(df.index >= "2024-07-01") & (df.index < "2025-01-01")]
    test = df[df.index >= "2025-01-01"]
    return train, val, test


def build_target(df, label_col, lead):
    d = df.copy()
    d["y"] = d[label_col].shift(-lead)
    return d.dropna(subset=["y"])


def tune_threshold(y_val, p_val, metric="CSI"):
    # restrict to sensible alert rates (0.5%-50%) so rare-event models do not collapse to "always positive"
    rates = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5]
    best_t, best_score = 0.5, -1
    for r in rates:
        t = float(np.quantile(p_val, 1 - r))
        m = rare_event_metrics(y_val, (p_val >= t).astype(int))
        s = m[metric]
        if not np.isnan(s) and s > best_score:
            best_score, best_t = s, t
    return best_t, best_score


def run_task(df, label_col, lead, title, prefix, shap_dump=None):
    d = build_target(df, label_col, lead)
    train, val, test = split(d)
    feats = feature_columns(df)
    Xtr, ytr = train[feats], train["y"].astype(int)
    Xva, yva = val[feats], val["y"].astype(int)
    Xte, yte = test[feats], test["y"].astype(int)
    print("\n{} lead={}h: train={} val={} test={} | pos rate train={:.4f} test={:.4f}".format(
        title, lead, len(train), len(val), len(test), ytr.mean(), yte.mean()))

    rows = []

    # baseline: persistence (assume next-`lead` hours behave like the most recent observed hour)
    pers = test[label_col].fillna(0).astype(int)
    rows.append({"model": "persistence", **rare_event_metrics(yte, pers)})

    # baseline: climatology by month x hour (train rates), pick threshold for base rate
    rate = train.assign(m=train.index.month, h=train.index.hour).groupby(["m", "h"])["y"].mean()
    clim = pd.DataFrame({"m": test.index.month, "h": test.index.hour}, index=test.index).join(rate, on=["m", "h"])["y"].fillna(ytr.mean())
    clim_pred = (clim >= clim.quantile(1 - max(yte.mean(), 0.01))).astype(int)
    rows.append({"model": "climatology", **rare_event_metrics(yte, clim_pred)})

    # Logistic Regression
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import average_precision_score
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0,
                                                           random_state=SEED))
    lr.fit(Xtr.fillna(0), ytr)
    p_tr, p_va, p_te = lr.predict_proba(Xtr.fillna(0))[:, 1], lr.predict_proba(Xva.fillna(0))[:, 1], lr.predict_proba(Xte.fillna(0))[:, 1]
    t_lr, _ = tune_threshold(yva, p_va)
    m = rare_event_metrics(yte, (p_te >= t_lr).astype(int))
    m["PR_AUC"] = average_precision_score(yte, p_te)
    m["threshold"] = t_lr
    rows.append({"model": "logistic_regression", **m})

    # XGBoost
    import xgboost as xgb
    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    clf = xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
                            tree_method="hist", n_jobs=4, random_state=SEED)
    clf.fit(Xtr.fillna(0), ytr)
    q_va, q_te = clf.predict_proba(Xva.fillna(0))[:, 1], clf.predict_proba(Xte.fillna(0))[:, 1]
    t_xgb, _ = tune_threshold(yva, q_va)
    m = rare_event_metrics(yte, (q_te >= t_xgb).astype(int))
    m["PR_AUC"] = average_precision_score(yte, q_te)
    m["threshold"] = t_xgb
    rows.append({"model": "xgboost", **m})

    res = pd.DataFrame(rows)
    res.insert(0, "lead_h", lead)
    res.insert(0, "target", label_col)
    save_table(res, prefix + "_metrics.csv")
    print(res.round(3).to_string(index=False))

    # feature importance
    imp = pd.Series(clf.feature_importances_, index=feats).sort_values(ascending=False).head(15)
    save_table(imp.reset_index().rename(columns={"index": "feature", 0: "importance"}), prefix + "_importance.csv")

    # precision-recall curve
    from sklearn.metrics import precision_recall_curve
    prec_l, rec_l, _ = precision_recall_curve(yte, p_te)
    prec_x, rec_x, _ = precision_recall_curve(yte, q_te)
    fig = plt.figure(figsize=(7, 5))
    plt.plot(rec_l, prec_l, label="LogReg (AP={:.3f})".format(average_precision_score(yte, p_te)))
    plt.plot(rec_x, prec_x, label="XGBoost (AP={:.3f})".format(average_precision_score(yte, q_te)))
    plt.axhline(yte.mean(), ls="--", color="grey", label="base rate ({:.4f})".format(yte.mean()))
    plt.xlabel("Recall (POD)")
    plt.ylabel("Precision (1 - FAR)")
    plt.title(title + " - Precision/Recall (test)")
    plt.legend()
    save_fig(fig, prefix + "_pr_curve.png")
    plt.close(fig)

    if shap_dump is not None:
        try:
            import shap
            expl = shap.TreeExplainer(clf)
            sv = expl.shap_values(Xte.fillna(0))
            fig = plt.figure(figsize=(8, 6))
            shap.summary_plot(sv, Xte.fillna(0), show=False, max_display=12)
            save_fig(fig, prefix + "_shap.png")
            plt.close(fig)
            print("SHAP saved for", prefix)
        except Exception as exc:
            print("SHAP failed:", exc)
    return res


def main():
    df = build_hourly()
    print("hourly frame:", df.shape, "| amber hours:", int(df["any_station_amber"].sum()))
    df.to_parquet(OUT / "task3_hourly_features.parquet")

    all_res = []
    for lead in (1, 3, 6):
        all_res.append(run_task(df, "any_station_amber", lead, "Task3a amber ({}h ahead)".format(lead),
                                "task3a_amber_lead{}".format(lead),
                                shap_dump=("tree" if lead == 1 else None)))
    for label_col, name in [("any_station_red", "red"), ("any_station_black", "black")]:
        all_res.append(run_task(df, label_col, 1, "Task3a {} (1h ahead)".format(name), "task3a_{}".format(name)))

    # Task 3(b): warning issuance within next 3 hours (from the warning-window labels)
    warn = load("hko/labels_warning_windows.csv")
    warn["t"] = as_hkt(warn["anchor_time_hkt"])
    warn = warn.set_index("t")
    wdf = df.join(warn[["label_warning_3h", "label_warning_6h", "label_warning_12h"]])
    wdf = wdf.rename(columns={"label_warning_3h": "warning_3h", "label_warning_6h": "warning_6h", "label_warning_12h": "warning_12h"})
    wdf = wdf.loc[wdf.index.intersection(IDX)]
    feat_exclude = {"any_station_amber", "any_station_red", "any_station_black", "warning_3h", "warning_6h", "warning_12h"}
    feats = [c for c in wdf.columns if c not in feat_exclude]
    d = wdf.dropna(subset=["warning_3h"]).copy()
    d["y"] = d["warning_3h"].astype(int)
    train = d[d.index < "2024-07-01"]; val = d[(d.index >= "2024-07-01") & (d.index < "2025-01-01")]; test = d[d.index >= "2025-01-01"]
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import average_precision_score
    import xgboost as xgb
    Xtr, ytr = train[feats].fillna(0), train["y"]; Xva, yva = val[feats].fillna(0), val["y"]; Xte, yte = test[feats].fillna(0), test["y"]
    rows = []
    pers = d["warning_3h"].shift(3).loc[test.index].fillna(0).astype(int)
    rows.append({"model": "persistence", **rare_event_metrics(yte, pers)})
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced",
                                                           random_state=SEED))
    lr.fit(Xtr, ytr); p_va = lr.predict_proba(Xva)[:, 1]; p_te = lr.predict_proba(Xte)[:, 1]
    t_lr, _ = tune_threshold(yva, p_va); m = rare_event_metrics(yte, (p_te >= t_lr).astype(int)); m["PR_AUC"] = average_precision_score(yte, p_te); m["threshold"] = t_lr
    rows.append({"model": "logistic_regression", **m})
    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    clf = xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=spw, eval_metric="aucpr", tree_method="hist", n_jobs=4,
                            random_state=SEED)
    clf.fit(Xtr, ytr); q_va = clf.predict_proba(Xva)[:, 1]; q_te = clf.predict_proba(Xte)[:, 1]
    t_xgb, _ = tune_threshold(yva, q_va); m = rare_event_metrics(yte, (q_te >= t_xgb).astype(int)); m["PR_AUC"] = average_precision_score(yte, q_te); m["threshold"] = t_xgb
    rows.append({"model": "xgboost", **m})
    res = pd.DataFrame(rows); res.insert(0, "target", "warning_3h"); res.insert(0, "lead_h", 0)
    save_table(res, "task3b_warning_3h_metrics.csv")
    print("\nTask3b warning_3h:"); print(res.round(3).to_string(index=False))
    all_res.append(res)

    combined = pd.concat(all_res, ignore_index=True)
    save_table(combined, "task3_all_metrics.csv")
    print("\nTask 3 complete.")


if __name__ == "__main__":
    main()
