import json

import numpy as np
import pandas as pd
from common_analysis import (CACHE, PSR_ORDER, TAB, as_hkt, load, rare_event_metrics,
                             save_fig, save_table, setup_matplotlib, wet_season)

plt = setup_matplotlib()


def reliability():
    fnd = load("hko/hko_fnd_archive.csv")
    fnd["issue_dt"] = as_hkt(fnd["issue_datetime_hkt"])
    fnd["target_dt"] = pd.to_datetime(fnd["target_date"])
    fnd["psr_ord"] = fnd["psr"].map(PSR_ORDER)
    fnd["rain_flag"] = (fnd["psr_ord"] >= 3).astype(int)  # Medium and above = significant rain likely
    fnd["month"] = fnd["target_dt"].dt.month
    fnd["wet"] = wet_season(fnd["month"])

    fnd = fnd.sort_values(["target_dt", "issue_dt"])
    g = fnd.groupby("target_dt", sort=True)
    fnd["rev_max"] = g["forecast_max_temp_c"].diff()
    fnd["rev_min"] = g["forecast_min_temp_c"].diff()
    fnd["rev_psr"] = g["psr_ord"].diff()
    fnd["flip"] = (g["rain_flag"].diff() != 0).astype(float)
    fnd.loc[fnd["rev_max"].isna(), "flip"] = np.nan

    revs = fnd.dropna(subset=["rev_max"]).copy()
    revs["abs_rev_max"] = revs["rev_max"].abs()
    revs["abs_rev_min"] = revs["rev_min"].abs()
    revs["rev_lead"] = revs["lead_time_days"]  # lead of the newer issue

    overall = {
        "n_snapshots": int(fnd["issue_dt"].nunique()),
        "n_target_dates": int(fnd["target_dt"].nunique()),
        "n_revisions": int(len(revs)),
        "MAR_max_temp_c": float(revs["abs_rev_max"].mean()),
        "MAR_min_temp_c": float(revs["abs_rev_min"].mean()),
        "mean_abs_rev_psr_step": float(revs["rev_psr"].abs().mean()),
        "flip_rate": float(fnd["flip"].mean(skipna=True)),
    }
    spread = fnd.groupby("target_dt").agg(
        spread_max_temp=("forecast_max_temp_c", lambda s: s.max() - s.min()),
        spread_min_temp=("forecast_min_temp_c", lambda s: s.max() - s.min()),
        n_forecasts=("forecast_max_temp_c", "size"),
    )
    overall["mean_spread_max_temp_c"] = float(spread["spread_max_temp"].mean())
    overall["mean_spread_min_temp_c"] = float(spread["spread_min_temp"].mean())
    save_table(pd.DataFrame([overall]), "task1_reliability_overall.csv")

    by_lead = revs.groupby("rev_lead").agg(
        MAR_max_temp_c=("abs_rev_max", "mean"),
        MAR_min_temp_c=("abs_rev_min", "mean"),
        n=("abs_rev_max", "size"),
    ).reset_index().rename(columns={"rev_lead": "lead_time_days"})
    save_table(by_lead, "task1_reliability_by_lead.csv")

    by_season = revs.groupby("wet").agg(MAR_max_temp_c=("abs_rev_max", "mean"), n=("abs_rev_max", "size")).reset_index()
    by_season["season"] = by_season["wet"].map({True: "wet (Apr-Sep)", False: "dry (Oct-Mar)"})
    save_table(by_season, "task1_reliability_by_season.csv")

    by_month = revs.groupby(revs["target_dt"].dt.month).agg(MAR_max_temp_c=("abs_rev_max", "mean"), n=("abs_rev_max", "size")).reset_index().rename(columns={"target_dt": "month"})
    save_table(by_month, "task1_reliability_by_month.csv")

    # statistical tests
    from scipy import stats
    tests = {}
    wet_rev = revs.loc[revs["wet"], "abs_rev_max"].dropna()
    dry_rev = revs.loc[~revs["wet"], "abs_rev_max"].dropna()
    tests["kruskal_wet_vs_dry"] = stats.kruskal(wet_rev, dry_rev)
    month_groups = [grp["abs_rev_max"].dropna().values for _, grp in revs.groupby(revs["target_dt"].dt.month) if len(grp) > 1]
    tests["kruskal_by_month"] = stats.kruskal(*month_groups)
    lead_groups = [grp["abs_rev_max"].dropna().values for _, grp in revs.groupby("rev_lead") if len(grp) > 1]
    tests["anova_by_lead"] = stats.f_oneway(*lead_groups)
    test_rows = []
    for name, res in tests.items():
        test_rows.append({"test": name, "statistic": float(res.statistic), "p_value": float(res.pvalue)})
    save_table(pd.DataFrame(test_rows), "task1_reliability_tests.csv")
    print("reliability overall:", json.dumps(overall, indent=2))
    print("reliability tests:", test_rows)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].bar(by_lead["lead_time_days"], by_lead["MAR_max_temp_c"], color="#4472c4")
    ax[0].set_xlabel("lead time (days)")
    ax[0].set_ylabel("MAR of forecast max temp (deg C)")
    ax[0].set_title("Forecast revision (MAR) by lead time")
    ax[1].bar(by_month["month"], by_month["MAR_max_temp_c"], color="#ed7d31")
    ax[1].set_xlabel("month")
    ax[1].set_ylabel("MAR (deg C)")
    ax[1].set_title("Forecast revision (MAR) by month")
    save_fig(fig, "task1_reliability_mar.png")
    plt.close(fig)
    return fnd, revs, overall


def validity_temperature(fnd):
    temp = load("hko/hko_daily_temp_wide.csv")
    stations = load("hko/stations.csv")[["temperature_station_code", "region", "station_name"]]
    stations = stations.rename(columns={"temperature_station_code": "station_code"})
    temp = temp.merge(stations, on="station_code", how="left")

    f = fnd[["target_date", "lead_time_days", "forecast_max_temp_c", "forecast_min_temp_c"]].copy()
    joined = f.merge(temp, left_on="target_date", right_on="date", how="inner")
    joined["wet"] = wet_season(pd.to_datetime(joined["date"]).dt.month)
    joined["err_max"] = joined["forecast_max_temp_c"] - joined["max_temp_c"]
    joined["err_min"] = joined["forecast_min_temp_c"] - joined["min_temp_c"]
    joined["abs_err_max"] = joined["err_max"].abs()
    joined["abs_err_min"] = joined["err_min"].abs()

    def agg_stats(d):
        return pd.Series({
            "bias_max": d["err_max"].mean(), "MAE_max": d["abs_err_max"].mean(), "RMSE_max": np.sqrt((d["err_max"] ** 2).mean()),
            "bias_min": d["err_min"].mean(), "MAE_min": d["abs_err_min"].mean(), "RMSE_min": np.sqrt((d["err_min"] ** 2).mean()),
            "n": len(d),
        })

    by_lead = joined.groupby("lead_time_days").apply(agg_stats, include_groups=False).reset_index()
    save_table(by_lead, "task1_validity_temp_by_lead.csv")
    by_region = joined.groupby("region").apply(agg_stats, include_groups=False).reset_index()
    save_table(by_region, "task1_validity_temp_by_region.csv")
    by_season = joined.groupby("wet").apply(agg_stats, include_groups=False).reset_index()
    save_table(by_season, "task1_validity_temp_by_season.csv")

    # OLS of absolute max-temp error
    import statsmodels.formula.api as smf
    d = joined.dropna(subset=["abs_err_max", "region", "lead_time_days"]).copy()
    d["region"] = d["region"].astype("category")
    ols = smf.ols("abs_err_max ~ lead_time_days + wet + C(region)", data=d).fit()
    with open(TAB / "task1_validity_temp_ols.txt", "w", encoding="utf-8") as fh:
        fh.write(ols.summary().as_text())
    print("OLS abs_err_max summary written; R2=%.4f" % ols.rsquared)

    # MixedLM with station random intercept
    mixed = smf.mixedlm("abs_err_max ~ lead_time_days + wet", data=d, groups=d["station_code"]).fit()
    with open(TAB / "task1_validity_temp_mixedlm.txt", "w", encoding="utf-8") as fh:
        fh.write(mixed.summary().as_text())
    print("MixedLM abs_err_max written")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(by_lead["lead_time_days"], by_lead["MAE_max"], "o-", label="max temp")
    ax[0].plot(by_lead["lead_time_days"], by_lead["MAE_min"], "s-", label="min temp")
    ax[0].set_xlabel("lead time (days)")
    ax[0].set_ylabel("MAE (deg C)")
    ax[0].set_title("Forecast temperature MAE by lead time")
    ax[0].legend()
    regions = by_region["region"].tolist()
    ax[1].bar(range(len(regions)), by_region["MAE_max"], color="#70ad47")
    ax[1].set_xticks(range(len(regions)))
    ax[1].set_xticklabels([r.replace(" ", "\n") for r in regions], fontsize=8)
    ax[1].set_ylabel("MAE (deg C)")
    ax[1].set_title("Forecast max-temp MAE by region")
    save_fig(fig, "task1_validity_temperature.png")
    plt.close(fig)
    return joined, by_lead, ols, mixed


def dm_test(err_a, err_b, h=1, power=2):
    """Diebold-Mariano test on the loss differential (loss_a - loss_b).

    Negative statistic => forecast A has lower loss than B. Uses an absolute
    (power=1) or squared (power=2) loss with the Harvey-Leybourne-Newbold
    small-sample correction.
    """
    from scipy import stats
    a = np.asarray(err_a, dtype=float)
    b = np.asarray(err_b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 10:
        return np.nan, np.nan, n
    d = np.abs(a) ** power - np.abs(b) ** power
    dbar = d.mean()
    var = np.mean((d - dbar) ** 2)
    for k in range(1, h):
        gamma_k = np.mean((d[:-k] - dbar) * (d[k:] - dbar))
        var += 2 * (1 - k / h) * gamma_k
    var /= n
    if var <= 0:
        return np.nan, np.nan, n
    dm = dbar / np.sqrt(var)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * (1 - stats.t.cdf(abs(dm), df=n - 1))
    return float(dm), float(p), n


def validity_dm(joined):
    """Diebold-Mariano: HKO forecast vs lead-matched persistence and climatology (max temp)."""
    d = joined.copy()
    d["date"] = pd.to_datetime(d["date"])
    obs = d[["station_code", "date", "max_temp_c"]].drop_duplicates(subset=["station_code", "date"])
    obs = obs.dropna(subset=["max_temp_c"])
    # lead-matched persistence: forecast at issue date = observed value at (target - lead)
    d["pers_date"] = d["date"] - pd.to_timedelta(d["lead_time_days"].fillna(0), unit="D")
    obs_key = obs.rename(columns={"date": "pers_date", "max_temp_c": "pers_max"})
    d = d.merge(obs_key, on=["station_code", "pers_date"], how="left")
    d["err_pers"] = d["pers_max"] - d["max_temp_c"]
    clim = (obs[obs["date"].dt.year == 2023]
            .assign(m=lambda x: x["date"].dt.month)
            .groupby(["station_code", "m"])["max_temp_c"].mean().rename("clim_max").reset_index())
    d = d.merge(clim, left_on=["station_code", d["date"].dt.month], right_on=["station_code", "m"], how="left")
    d["err_clim"] = d["clim_max"] - d["max_temp_c"]

    rows = []
    for lead in sorted(d["lead_time_days"].dropna().unique()):
        sub = d[d["lead_time_days"] == lead]
        dm_p, p_p, n_p = dm_test(sub["err_max"], sub["err_pers"])
        dm_c, p_c, n_c = dm_test(sub["err_max"], sub["err_clim"])
        rows.append({"lead_time_days": int(lead), "n": n_p,
                     "MAE_hko": sub["err_max"].abs().mean(),
                     "MAE_persistence": sub["err_pers"].abs().mean(),
                     "MAE_climatology": sub["err_clim"].abs().mean(),
                     "DM_vs_persistence": dm_p, "p_vs_persistence": p_p,
                     "DM_vs_climatology": dm_c, "p_vs_climatology": p_c})
    overall_p = dm_test(d["err_max"], d["err_pers"])
    overall_c = dm_test(d["err_max"], d["err_clim"])
    out = pd.DataFrame(rows)
    save_table(out, "task1_diebold_mariano.csv")
    print("Diebold-Mariano (max temp) vs persistence:", overall_p, "| vs climatology:", overall_c)
    print(out.round(3).to_string(index=False))
    return out


def validity_rainfall(fnd):
    # territory ground truth: HKO HQ daily rainfall from RYES
    ryes = load("hko/hko_daily_weather.csv")
    hko = ryes[(ryes["location"] == "Hong Kong Observatory") & (ryes["element"] == "rainfall_mm")].copy()
    hko["date"] = pd.to_datetime(hko["report_date"].astype(str), format="%Y%m%d").dt.strftime("%Y-%m-%d")
    hko = hko.groupby("date")["value"].max().reset_index().rename(columns={"value": "obs_rain_mm"})

    f = fnd.copy()
    f["psr_ord"] = f["psr"].map(PSR_ORDER)
    f["pred_rain"] = (f["psr_ord"] >= 3).astype(int)
    j = f.merge(hko, left_on="target_date", right_on="date", how="inner")
    for thr in [0.1, 1.0, 5.0, 10.0]:
        j["obs_rain"] = (j["obs_rain_mm"] >= thr).astype(int)
        m = rare_event_metrics(j["obs_rain"], j["pred_rain"])
        m["threshold_mm"] = thr
        m["psr_rule"] = "PSR>=Medium"
        save_table(pd.DataFrame([m]), "task1_validity_rainfall_thr{}.csv".format(thr))
        print("rainfall validity thr=%.1f:" % thr, {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})
    # correlation psr ordinal vs rainfall
    corr = j[["psr_ord", "obs_rain_mm"]].corr(method="spearman").iloc[0, 1]
    save_table(pd.DataFrame([{"metric": "spearman_psr_vs_daily_rain",
                             "value": float(corr), "n": len(j)}]),
               "task1_validity_rainfall_spearman.csv")
    print("Spearman corr(psr_ordinal, daily rain mm) = %.3f" % corr)
    return j, corr


def main():
    fnd, revs, overall = reliability()
    temp_df, by_lead, ols, mixed = validity_temperature(fnd)
    validity_dm(temp_df)
    rain_df, corr = validity_rainfall(fnd)
    print("\nTask 1 complete.")


if __name__ == "__main__":
    main()
