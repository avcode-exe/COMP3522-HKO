"""Task 3 (extended): Markov-chain states, exponential smoothing / SARIMAX
time-series forecasts, and a discrete-time survival model for warning lead time.

These complement the persistence/climatology/logistic/XGBoost models in task3.py.
"""
import numpy as np
import pandas as pd
from common_analysis import (as_hkt, load, rare_event_metrics, save_fig, save_table,
                             setup_matplotlib, wet_season)

from task3 import build_hourly

plt = setup_matplotlib()
H_DEFAULT = 24


def severity(df):
    sev = pd.Series(0, index=df.index)
    sev[df["any_station_amber"].fillna(0) > 0] = 1
    sev[df["any_station_red"].fillna(0) > 0] = 2
    sev[df["any_station_black"].fillna(0) > 0] = 3
    return sev.astype(int)


def markov_chain(df):
    sev = severity(df)
    train = sev[sev.index < "2024-07-01"].values
    counts = np.zeros((4, 4))
    for a, b in zip(train[:-1], train[1:]):
        counts[a, b] += 1
    row = counts.sum(axis=1, keepdims=True)
    row[row == 0] = 1
    P = counts / row
    trans = pd.DataFrame(P, index=["none", "amber", "red", "black"],
                         columns=["none", "amber", "red", "black"])
    trans.index.name = "from_state"
    save_table(trans.reset_index(), "task3_markov_transition.csv")
    print("Markov transition matrix:\n", trans.round(3).to_string())

    test_idx = sev[sev.index >= "2025-01-01"].index
    cur_test = sev.loc[test_idx].values
    rows = []
    for lead in (1, 3):
        Pl = np.linalg.matrix_power(P, lead)
        p_amber = np.array([Pl[s, 1:].sum() for s in cur_test])
        pred = (p_amber >= 0.5).astype(int)
        yt_raw = sev.shift(-lead).loc[test_idx]
        mt = yt_raw.notna().values
        yt = (yt_raw.values[mt] >= 1).astype(int)
        m = rare_event_metrics(yt, pred[mt])
        m["Brier"] = float(np.mean((p_amber[mt] - yt) ** 2))
        m["lead_h"] = lead
        m["state_rule"] = "P^lead(amber)>=0.5"
        rows.append(m)
    out = pd.DataFrame(rows)
    out.insert(0, "model", "markov_chain")
    save_table(out, "task3_markov_metrics.csv")

    fig = plt.figure(figsize=(5, 4))
    plt.imshow(P, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(4), ["none", "amber", "red", "black"])
    plt.yticks(range(4), ["none", "amber", "red", "black"])
    plt.xlabel("next state")
    plt.ylabel("current state")
    plt.title("Markov transition probabilities (train)")
    for i in range(4):
        for j in range(4):
            plt.text(j, i, f"{P[i,j]:.2f}", ha="center", va="center",
                     color="white" if P[i, j] > 0.5 else "black", fontsize=9)
    plt.colorbar()
    save_fig(fig, "task3_markov_transition.png")
    plt.close(fig)
    return out


def _daily_series():
    ryes = load("hko/hko_daily_weather.csv")
    hko = ryes[(ryes["location"] == "Hong Kong Observatory") & (ryes["element"] == "rainfall_mm")].copy()
    hko["date"] = pd.to_datetime(hko["report_date"].astype(str), format="%Y%m%d")
    rain = hko.groupby("date")["value"].max().rename("rainfall_mm")

    temp = load("hko/hko_daily_temp_wide.csv")
    temp["date"] = pd.to_datetime(temp["date"])
    tmax = temp.groupby("date")["max_temp_c"].mean().rename("max_temp_c")

    idx = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    return pd.DataFrame(index=idx).join(rain).join(tmax).interpolate(limit_direction="both")


def ts_models():
    series = _daily_series()
    H = 30
    train = series.iloc[:-H]
    test = series.iloc[-H:]
    rows = []
    for name in ("rainfall_mm", "max_temp_c"):
        tr = train[name].astype(float)
        te = test[name].astype(float)

        def score(pred, label):
            pred = np.asarray(pred, dtype=float)
            rows.append({"series": name, "model": label,
                         "MAE": float(np.mean(np.abs(pred - te.values))),
                         "RMSE": float(np.sqrt(np.mean((pred - te.values) ** 2)))})

        score(np.repeat(tr.iloc[-1], len(te)), "persistence")
        score(series[name].shift(7).loc[test.index].values, "seasonal_naive_7d")

        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            es = ExponentialSmoothing(tr.values, trend="add", seasonal="add",
                                      seasonal_periods=7, initialization_method="estimated").fit()
            score(es.forecast(len(te)), "exp_smoothing")
        except Exception as exc:
            print("ETS failed for", name, exc)

        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            sar = SARIMAX(tr.values, order=(1, 0, 1), seasonal_order=(1, 0, 1, 7),
                          enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
            score(sar.forecast(len(te)), "sarimax")
        except Exception as exc:
            print("SARIMAX failed for", name, exc)

    out = pd.DataFrame(rows)
    save_table(out, "task3_timeseries_metrics.csv")
    print("Time-series forecast (30-day horizon):")
    print(out.round(3).to_string(index=False))
    return out


def survival(df):
    warn = load("hko/hko_rainstorm_warning_history.csv")
    wtimes = as_hkt(warn["issue_datetime_hkt"]).dropna().sort_values().values

    anchors = df.index[(df.index.minute == 0)][::6]
    fixed = ["cw_max", "cw_max_max6", "cw_sum_sum6", "om_precip", "hour", "wet"]
    recs = []
    for t in anchors:
        future = wtimes[wtimes >= np.datetime64(t)]
        T = H_DEFAULT if len(future) == 0 else int((future[0] - np.datetime64(t)) / np.timedelta64(1, "h"))
        event = int(T <= H_DEFAULT)
        obs = min(T, H_DEFAULT) if event else H_DEFAULT
        base = df.loc[t, fixed]
        for k in range(1, obs + 1):
            rec = {"period": k, "y": int(k == obs and event == 1)}
            for c in fixed:
                rec[c] = base[c]
            recs.append(rec)
    pp = pd.DataFrame(recs)
    pp["log_rain"] = np.log1p(pp["cw_max"].fillna(0))
    pp["log_rain6"] = np.log1p(pp["cw_max_max6"].fillna(0))
    pp["log_precip"] = np.log1p(pp["om_precip"].fillna(0))
    print("survival person-period rows:", len(pp), "| events:", int(pp["y"].sum()))

    import statsmodels.api as sm
    X = pp[["period", "log_rain", "log_rain6", "log_precip", "hour", "wet"]].astype(float)
    X = sm.add_constant(X)
    model = sm.Logit(pp["y"], X).fit(disp=False, maxiter=200)
    coef = pd.DataFrame({"term": model.params.index, "coef": model.params.values,
                         "se": model.bse.values, "p_value": model.pvalues.values})
    coef["odds_ratio"] = np.exp(coef["coef"])
    save_table(coef, "task3_survival_coefficients.csv")
    print(coef.round(4).to_string(index=False))
    return coef


def main():
    df = build_hourly()
    markov_chain(df)
    ts_models()
    survival(df)
    print("\nTask 3 extended models complete.")


if __name__ == "__main__":
    main()
