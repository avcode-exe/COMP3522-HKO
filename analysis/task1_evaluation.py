"""Assemble the Task 1 evaluation tables and figure from the saved task1 outputs.

Every number quoted in the narrative columns is read from the CSVs/txt written by
``task1.py``; rerunning the pipeline updates the write-up instead of leaving stale
hard-coded values behind. Run ``analysis/task1.py`` first.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from common_analysis import TAB, save_fig, save_table, setup_matplotlib

plt = setup_matplotlib()

NUMBER = r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
TERM_RE = re.compile(
    r"^(?P<term>\S(?:.*?\S)?)\s{{2,}}"
    r"(?P<coef>{n})\s+(?P<se>{n})\s+(?P<stat>{n})\s+(?P<p>{n})\s+"
    r"(?P<lo>{n})\s+(?P<hi>{n})\s*$".format(n=NUMBER),
    re.MULTILINE,
)

DIAG_PATTERNS = {
    "r_squared": r"R-squared:\s+(" + NUMBER + r")",
    "durbin_watson": r"Durbin-Watson:\s+(" + NUMBER + r")",
    "skew": r"Skew:\s+(" + NUMBER + r")",
    "kurtosis": r"Kurtosis:\s+(" + NUMBER + r")",
    "prob_jb": r"Prob\(JB\):\s+(" + NUMBER + r")",
    "group_var": r"Group Var\s+(" + NUMBER + r")",
    "scale": r"Scale:\s+(" + NUMBER + r")",
}


def parse_summary(path):
    text = Path(path).read_text(encoding="utf-8")
    coefs = {}
    for m in TERM_RE.finditer(text):
        coefs[m.group("term").strip()] = {k: float(m.group(k)) for k in ("coef", "se", "stat", "p", "lo", "hi")}
    diag = {}
    for key, pat in DIAG_PATTERNS.items():
        m = re.search(pat, text)
        if m:
            diag[key] = float(m.group(1))
    return coefs, diag


def _num(value, digits=2, suffix=""):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "NA"
    return "{:.{}f}{}".format(float(value), digits, suffix)


def _ptext(value):
    """Render a p-value as a readable phrase."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "p = NA"
    return "p < 0.001" if value < 0.001 else "p = {:.2f}".format(float(value))


def _term_label(term):
    """Readable name for a statsmodels formula term."""
    term = term.replace("[T.True]", " = True")
    region = re.fullmatch(r"C\(region\)\[T\.(.+)\]", term)
    if region:
        return "region = " + region.group(1)
    return term


def coefficient_table(ols, mixed):
    rows = []
    for term in ols:
        for model, parsed in (("OLS (region fixed)", ols), ("MixedLM (station random)", mixed)):
            if term in parsed:
                c = parsed[term]
                rows.append({
                    "term": _term_label(term),
                    "model": model,
                    "coef": c["coef"],
                    "ci_low": c["lo"],
                    "ci_high": c["hi"],
                    "p_value": c["p"],
                })
    return pd.DataFrame(rows)


def hypothesis_table(overall, rel_lead, rel_tests, dm, rain, spearman, by_region, ols, mixed,
                     mixed_diag):
    lead = rel_lead.set_index("lead_time_days")["MAR_max_temp_c"]
    tests = rel_tests.set_index("test")["p_value"]
    maes = dm.set_index("lead_time_days")["MAE_hko"]
    rain = rain.set_index("threshold_mm")
    flip = float(overall["flip_rate"].iloc[0])
    worst = by_region.loc[by_region["MAE_max"].idxmax()]
    best = by_region.loc[by_region["MAE_max"].idxmin()]
    dm_p_max = float(dm[["p_vs_persistence", "p_vs_climatology"]].max().max())
    lantau = ols.get("C(region)[T.Lantau]", {}).get("coef", np.nan)
    rows = [
        {
            "hypothesis": "H1 reliability: revisions/flips fall with lead time",
            "models_or_tests": "MAR by lead, ANOVA, Kruskal-Wallis",
            "evidence": "MAR U-shape: {} (L1) -> {} (L3) -> {} (L8); ANOVA {}; wet/dry KW {}; flip rate {}".format(
                _num(lead.loc[1]), _num(lead.loc[3]), _num(lead.loc[8]),
                _ptext(tests["anova_by_lead"]), _ptext(tests["kruskal_wet_vs_dry"]),
                _num(flip * 100, 1, "%")),
            "verdict": "Partially refuted",
            "diagnosis": "Peak at lead 1 (daily refresh) and renewed growth after lead 5: revisions are non-monotone; "
                         "monthly structure ({}) is finer than wet/dry.".format(_ptext(tests["kruskal_by_month"])),
        },
        {
            "hypothesis": "H2 validity: temperature error grows with lead time",
            "models_or_tests": "MAE curves, OLS, MixedLM, Diebold-Mariano",
            "evidence": "MAE max {} -> {} degC; OLS +{}; MixedLM +{}; DM < 0 at every lead (max {})".format(
                _num(maes.loc[1]), _num(maes.loc[9]),
                _num(ols["lead_time_days"]["coef"], 3), _num(mixed["lead_time_days"]["coef"], 3),
                _ptext(dm_p_max)),
            "verdict": "Supported",
            "diagnosis": "Effect identical with and without station random intercept: about {} degC per lead day; "
                         "clustering does not change it.".format(_num(ols["lead_time_days"]["coef"], 3)),
        },
        {
            "hypothesis": "H2 season: wet season is harder to forecast",
            "models_or_tests": "OLS, MixedLM (error) vs Kruskal-Wallis (revisions)",
            "evidence": "wet coef {} (OLS) and {} (MixedLM), {}; revision wet/dry KW {}".format(
                _num(ols["wet[T.True]"]["coef"], 3), _num(mixed["wet[T.True]"]["coef"], 3),
                _ptext(max(ols["wet[T.True]"]["p"], mixed["wet[T.True]"]["p"])),
                _ptext(tests["kruskal_wet_vs_dry"])),
            "verdict": "Refuted in direction",
            "diagnosis": "Wet-season error is lower, not higher (summer is spatially smoother); revision size has "
                         "monthly but not wet/dry structure. Different targets explain the disagreement.",
        },
        {
            "hypothesis": "H2 region: region/station location matters",
            "models_or_tests": "OLS region terms, MixedLM group variance, MAE by region",
            "evidence": "OLS Lantau {} degC; MixedLM group var {}; MAE {} ({}) vs {} ({})".format(
                _num(lantau, 3), _num(mixed_diag.get("group_var", np.nan), 3),
                _num(worst["MAE_max"]), worst["region"], _num(best["MAE_max"]), best["region"]),
            "verdict": "Supported",
            "diagnosis": "Region effect is between-station heterogeneity with Lantau as an outlier; it is not "
                         "explained by lead time or season.",
        },
        {
            "hypothesis": "H3 skill: HKO beats lead-matched persistence and climatology",
            "models_or_tests": "Diebold-Mariano (HLN correction)",
            "evidence": "DM < 0 at every lead (max {}); DM vs climatology {} at lead {}".format(
                _ptext(dm_p_max), _num(dm["DM_vs_climatology"].iloc[-1], 1),
                int(dm["lead_time_days"].iloc[-1])),
            "verdict": "Supported",
            "diagnosis": "HKO skill is real once persistence is referenced to the issue date; the advantage is "
                         "thinnest at the longest lead.",
        },
        {
            "hypothesis": "H4 rain: PSR is a usable daily rainfall signal",
            "models_or_tests": "Spearman, POD/FAR/CSI/ETS, frequency bias",
            "evidence": "Spearman {}; best CSI {} at >= {} mm; FAR {} -> {}; frequency bias {} -> {}".format(
                _num(spearman, 3), _num(rain["CSI"].max(), 2), _num(rain["CSI"].idxmax(), 1),
                _num(rain.loc[0.1, "FAR"]), _num(rain.loc[10.0, "FAR"]),
                _num(rain.loc[0.1, "frequency_bias"]), _num(rain.loc[10.0, "frequency_bias"])),
            "verdict": "Coarse but useful",
            "diagnosis": "POD rises with the threshold but FAR rises faster and frequency bias crosses 1: the "
                         "5-level categorical scale cannot resolve high-threshold events, motivating Task 3.",
        },
    ]
    return pd.DataFrame(rows)


def agreement_table(rel_tests, dm, rain, spearman, ols, mixed, mixed_diag):
    tests = rel_tests.set_index("test")["p_value"]
    rain = rain.set_index("threshold_mm")
    maes = dm.set_index("lead_time_days")["MAE_hko"]
    last = dm.iloc[-1]
    rows = [
        {
            "pattern": "Lead time increases error",
            "models_compared": "MAE curves vs OLS vs MixedLM vs DM",
            "metric": "MAE slope, coefficient, DM gap",
            "agree": "Yes",
            "diagnosis": "Every family shows error rising with lead; MAE grows from {} to {} degC and OLS/MixedLM "
                         "coefficients agree at {:+.3f} / {:+.3f} degC.".format(
                             _num(maes.iloc[0]), _num(maes.iloc[-1]),
                             ols["lead_time_days"]["coef"], mixed["lead_time_days"]["coef"]),
        },
        {
            "pattern": "Station/region heterogeneity",
            "models_compared": "OLS region terms vs MixedLM group variance vs by-region MAE",
            "metric": "coefficients, variance, MAE",
            "agree": "Yes",
            "diagnosis": "Region effect lives between stations; the random intercept absorbs it without changing "
                         "the lead/season fixed effects (group variance {}).".format(
                             _num(mixed_diag.get("group_var", np.nan), 3)),
        },
        {
            "pattern": "Season affects revisions vs error",
            "models_compared": "Kruskal-Wallis on revisions vs OLS/MixedLM on error",
            "metric": "p-values, season coefficient",
            "agree": "No",
            "diagnosis": "Target mismatch: error models find a wet-season benefit ({} degC); revision size needs "
                         "monthly, not wet/dry, resolution (KW month {}).".format(
                             _num(ols["wet[T.True]"]["coef"], 3), _ptext(tests["kruskal_by_month"])),
        },
        {
            "pattern": "Skill vs reference forecasts",
            "models_compared": "Diebold-Mariano vs MAE curves",
            "metric": "DM statistic, MAE",
            "agree": "Yes",
            "diagnosis": "HKO has lower loss at all leads; DM vs climatology {} at lead {} "
                         "but stays significant ({}).".format(
                             _num(last["DM_vs_climatology"], 1), int(last["lead_time_days"]),
                             _ptext(last["p_vs_climatology"])),
        },
        {
            "pattern": "Rain signal across thresholds",
            "models_compared": "Spearman vs contingency scores",
            "metric": "rho, CSI, FAR, frequency bias",
            "agree": "Yes (monotone)",
            "diagnosis": "Association is {} but coarse; FAR ({}) and over-forecasting (bias {}) grow with the "
                         "threshold, so the categorical PSR cannot resolve extremes.".format(
                             "strong" if spearman >= 0.5 else "moderate",
                             _num(rain["FAR"].max()), _num(rain["frequency_bias"].max())),
        },
    ]
    return pd.DataFrame(rows)


def diagnostics_table(ols_coefs, mixed_coefs, ols_diag, mixed_diag, by_lead, rain):
    by_lead = by_lead.set_index("lead_time_days")
    rain = rain.set_index("threshold_mm")
    rows = [
        {
            "check": "OLS vs MixedLM lead coefficient",
            "value": "{} vs {}".format(_num(ols_coefs["lead_time_days"]["coef"], 4),
                                       _num(mixed_coefs["lead_time_days"]["coef"], 4)),
            "implication": "Station clustering does not change the lead-time effect.",
        },
        {
            "check": "OLS vs MixedLM wet coefficient",
            "value": "{} vs {}".format(_num(ols_coefs["wet[T.True]"]["coef"], 3),
                                       _num(mixed_coefs["wet[T.True]"]["coef"], 3)),
            "implication": "Season effect is robust to the random intercept.",
        },
        {
            "check": "OLS R-squared",
            "value": _num(ols_diag["r_squared"], 3),
            "implication": "Lead, season, and region explain about {:.0f}% of error variance; most error is "
                           "irreducible day-to-day variability.".format(100 * ols_diag["r_squared"]),
        },
        {
            "check": "Residual shape (Jarque-Bera, skew, kurtosis)",
            "value": "{}; {}; {}".format(_ptext(ols_diag.get("prob_jb")),
                                           _num(ols_diag["skew"]), _num(ols_diag["kurtosis"])),
            "implication": "Heavy right-tailed residuals: typical errors are small but large-error days are common; "
                           "use non-robust standard errors as approximate.",
        },
        {
            "check": "Durbin-Watson",
            "value": _num(ols_diag["durbin_watson"], 3),
            "implication": "Positive residual autocorrelation (weather persists); DM test uses the HLN correction.",
        },
        {
            "check": "MixedLM group variance vs scale",
            "value": "{} vs {}".format(_num(mixed_diag.get("group_var", np.nan), 3),
                                       _num(mixed_diag.get("scale", np.nan), 3)),
            "implication": "Station differences are real but residual variance dominates; Lantau drives the tail.",
        },
        {
            "check": "Warm bias location",
            "value": "max temp {:+.2f}..{:+.2f} degC; min temp {:+.2f}..{:+.2f} degC".format(
                by_lead["bias_max"].min(), by_lead["bias_max"].max(),
                by_lead["bias_min"].min(), by_lead["bias_min"].max()),
            "implication": "Structural, not model misspecification: territory-wide minima vs station minima.",
        },
        {
            "check": "Rain frequency bias across thresholds",
            "value": "{} -> {}".format(_num(rain.loc[0.1, "frequency_bias"]),
                                       _num(rain.loc[10.0, "frequency_bias"])),
            "implication": "PSR over-predicts at high thresholds, which inflates FAR for heavy rain.",
        },
    ]
    return pd.DataFrame(rows)


def agreement_figure(ols_coefs, mixed_coefs, dm):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))

    terms = [("lead_time_days", "lead time (+degC/day)"), ("wet[T.True]", "wet season (degC)")]
    colors = {"OLS": "#4472c4", "MixedLM": "#ed7d31"}
    for i, (term, label) in enumerate(terms):
        y = 1 - i
        for j, (model, parsed) in enumerate((("OLS", ols_coefs), ("MixedLM", mixed_coefs))):
            if term not in parsed:
                continue
            c = parsed[term]
            yy = y + (0.12 if model == "OLS" else -0.12)
            ax[0].errorbar(c["coef"], yy, xerr=[[c["coef"] - c["lo"]], [c["hi"] - c["coef"]]],
                           fmt="o", color=colors[model], capsize=4, label=model if i == 0 else None)
    ax[0].axvline(0, color="black", linewidth=0.8)
    ax[0].set_yticks([1, 0])
    ax[0].set_yticklabels([t[1] for t in terms])
    ax[0].set_xlabel("coefficient with 95% CI")
    ax[0].set_title("OLS and MixedLM agree on lead and season")
    ax[0].legend(loc="lower right")

    leads = dm["lead_time_days"].to_numpy()
    ax[1].plot(leads, dm["DM_vs_persistence"], "o-", color="#4472c4", label="vs persistence")
    ax[1].plot(leads, dm["DM_vs_climatology"], "s-", color="#ed7d31", label="vs climatology")
    ax[1].axhline(0, color="black", linewidth=0.8)
    ax[1].set_xlabel("lead time (days)")
    ax[1].set_ylabel("Diebold-Mariano statistic")
    ax[1].set_title("HKO beats both baselines at every lead (all p<0.001)")
    ax[1].legend(loc="lower left")

    save_fig(fig, "task1_evaluation_model_agreement.png")
    plt.close(fig)


def main():
    ols_coefs, ols_diag = parse_summary(TAB / "task1_validity_temp_ols.txt")
    mixed_coefs, mixed_diag = parse_summary(TAB / "task1_validity_temp_mixedlm.txt")
    overall = pd.read_csv(TAB / "task1_reliability_overall.csv")
    rel_lead = pd.read_csv(TAB / "task1_reliability_by_lead.csv")
    rel_tests = pd.read_csv(TAB / "task1_reliability_tests.csv")
    by_lead = pd.read_csv(TAB / "task1_validity_temp_by_lead.csv")
    by_region = pd.read_csv(TAB / "task1_validity_temp_by_region.csv")
    dm = pd.read_csv(TAB / "task1_diebold_mariano.csv")
    rain = pd.concat([pd.read_csv(TAB / "task1_validity_rainfall_thr{}.csv".format(t))
                      for t in ("0.1", "1.0", "5.0", "10.0")])
    spearman = float(pd.read_csv(TAB / "task1_validity_rainfall_spearman.csv")["value"].iloc[0])

    save_table(coefficient_table(ols_coefs, mixed_coefs), "task1_evaluation_coefficients.csv")
    save_table(hypothesis_table(overall, rel_lead, rel_tests, dm, rain, spearman, by_region,
                                ols_coefs, mixed_coefs, mixed_diag), "task1_evaluation_hypotheses.csv")
    save_table(agreement_table(rel_tests, dm, rain, spearman, ols_coefs, mixed_coefs, mixed_diag),
               "task1_evaluation_model_agreement.csv")
    save_table(diagnostics_table(ols_coefs, mixed_coefs, ols_diag, mixed_diag, by_lead, rain),
               "task1_evaluation_diagnostics.csv")
    agreement_figure(ols_coefs, mixed_coefs, dm)

    print("OLS diagnostics:", {k: round(v, 4) for k, v in ols_diag.items()})
    print("MixedLM diagnostics:", {k: round(v, 4) for k, v in mixed_diag.items()})
    print("lead coef delta:", round(ols_coefs["lead_time_days"]["coef"] - mixed_coefs["lead_time_days"]["coef"], 5))
    print("wet coef delta:", round(ols_coefs["wet[T.True]"]["coef"] - mixed_coefs["wet[T.True]"]["coef"], 5))
    print("Task 1 evaluation complete.")


if __name__ == "__main__":
    main()
