"""Moran's I, distance correlograms, and neighbor lead-lag on fixed graphs."""

import numpy as np
import pandas as pd
from scipy import stats

from graph.common import (
    as_hkt,
    clean_id,
    load,
    pairwise_haversine_km,
    pairwise_xy_km,
    save_fig,
    save_table,
    setup_matplotlib,
    wet_season,
)
from graph.panel import row_nanmax

plt = setup_matplotlib()
RNG = np.random.default_rng(0)


def morans_i(x, weights):
    x = np.asarray(x, dtype=float)
    mask = np.isfinite(x)
    if int(mask.sum()) < 3:
        return np.nan
    idx = np.flatnonzero(mask)
    z = x[idx]
    z = z - z.mean()
    ww = np.asarray(weights, dtype=float)[np.ix_(idx, idx)].copy()
    np.fill_diagonal(ww, 0.0)
    total_w = ww.sum()
    denom = float(np.dot(z, z))
    if total_w <= 0 or denom <= 0:
        return np.nan
    numer = float((z[:, None] * ww * z[None, :]).sum())
    return (len(z) / total_w) * (numer / denom)


def morans_i_rows(x, weights):
    return np.asarray([morans_i(row, weights) for row in np.asarray(x, dtype=float)], dtype=float)


def permutation_pvalue(x, weights, observed_mean, n_perm=99):
    x = np.asarray(x, dtype=float)
    if len(x) == 0 or not np.isfinite(observed_mean):
        return np.nan
    null = np.empty(n_perm, dtype=float)
    for p in range(n_perm):
        shuffled = np.array(x, dtype=float, copy=True)
        for row in shuffled:
            mask = np.isfinite(row)
            if mask.sum() > 1:
                row[mask] = RNG.permutation(row[mask])
        null[p] = np.nanmean(morans_i_rows(shuffled, weights))
    # One-sided: spatial correlation larger than a station shuffle.
    return float((np.sum(null >= observed_mean) + 1) / (n_perm + 1))


def _pair_corr(a, b, min_n=24 * 30):
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < min_n:
        return np.nan
    aa, bb = a[ok], b[ok]
    if aa.std() == 0 or bb.std() == 0:
        return np.nan
    return float(np.corrcoef(aa, bb)[0, 1])


def correlogram(rain, observed, dist, bins=(0, 5, 10, 20, 40, 80)):
    rain = np.where(observed, rain, np.nan)
    n = rain.shape[1]
    rows = []
    pair_d, pair_c_all, pair_c_wet = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(dist[i, j])
            both = np.isfinite(rain[:, i]) & np.isfinite(rain[:, j])
            corr_all = _pair_corr(rain[:, i], rain[:, j])
            wet = both & ((rain[:, i] >= 0.1) | (rain[:, j] >= 0.1))
            corr_wet = _pair_corr(np.where(wet, rain[:, i], np.nan), np.where(wet, rain[:, j], np.nan), min_n=48)
            pair_d.append(d)
            pair_c_all.append(corr_all)
            pair_c_wet.append(corr_wet)
    pair_d = np.asarray(pair_d)
    pair_c_all = np.asarray(pair_c_all)
    pair_c_wet = np.asarray(pair_c_wet)
    edges = list(bins)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (pair_d >= lo) & (pair_d < hi)
        rows.append({
            "distance_lo_km": lo,
            "distance_hi_km": hi,
            "n_pairs": int(sel.sum()),
            "corr_all_hours": float(np.nanmean(pair_c_all[sel])) if sel.any() else np.nan,
            "corr_when_either_wet": float(np.nanmean(pair_c_wet[sel])) if sel.any() else np.nan,
        })
    table = pd.DataFrame(rows)
    mid = (table["distance_lo_km"] + table["distance_hi_km"]) / 2.0
    try:
        rho, pvalue = stats.spearmanr(mid, table["corr_when_either_wet"], nan_policy="omit")
        rho, pvalue = float(rho), float(pvalue)
    except ValueError:
        rho, pvalue = np.nan, np.nan
    return table, rho, pvalue


def lead_lag(rain, observed, ii, jj):
    rain = np.where(observed, rain, np.nan)
    same, lagged, own = [], [], []
    for i, j in zip(ii, jj):
        same.append(_pair_corr(rain[:, i], rain[:, j], min_n=48))
        lagged.append(_pair_corr(rain[1:, i], rain[:-1, j], min_n=48))
        own.append(_pair_corr(rain[1:, i], rain[:-1, i], min_n=48))
    return {
        "n_edges": len(ii),
        "corr_neighbor_same_hour": float(np.nanmean(same)),
        "corr_neighbor_lag1": float(np.nanmean(lagged)),
        "corr_own_lag1": float(np.nanmean(own)),
    }


def _eligible_hours(rain, observed, times, mode):
    max_rain = row_nanmax(np.where(observed, rain, np.nan), axis=1)
    n_obs = observed.sum(axis=1)
    base = n_obs >= 10
    if mode == "wet_season":
        return base & wet_season(pd.DatetimeIndex(times).month)
    if mode == "raining":
        return base & np.isfinite(max_rain) & (max_rain >= 1.0)
    raise KeyError(mode)


def spatial_summary(panel, graph):
    rain = np.where(panel["observed"], panel["rain"], np.nan)
    weights = graph["adj"]
    rows = []
    month_rows = []
    times = pd.DatetimeIndex(panel["times"])
    for mode in ("wet_season", "raining"):
        sel = _eligible_hours(panel["rain"], panel["observed"], times, mode)
        sample = rain[sel]
        values = morans_i_rows(sample, weights)
        mean_i = float(np.nanmean(values))
        # Permute a fixed sample so the p-value stays cheap on CPU.
        take = np.flatnonzero(sel)
        if len(take) > 200:
            take = RNG.choice(take, size=200, replace=False)
        sample_i = float(np.nanmean(morans_i_rows(rain[take], weights)))
        pvalue = permutation_pvalue(rain[take], weights, sample_i, n_perm=99)
        rows.append({"subset": mode, "n_hours": int(sel.sum()), "mean_morans_i": mean_i, "permutation_p": pvalue})
        print("Moran's I", mode, round(mean_i, 3), "p", pvalue)
    by_month = []
    raining = _eligible_hours(panel["rain"], panel["observed"], times, "raining")
    for month in range(1, 13):
        sel = raining & (times.month == month)
        values = morans_i_rows(rain[sel], weights) if sel.any() else np.array([np.nan])
        by_month.append({"month": month, "n_hours": int(sel.sum()), "mean_morans_i": float(np.nanmean(values))})
    month_rows = pd.DataFrame(by_month)
    dist = pairwise_haversine_km(panel["latitude"], panel["longitude"]) if "latitude" in panel else None
    return pd.DataFrame(rows), month_rows, dist


def run_spatial(panel, cowin_graph, node_df, cedd_nodes, cedd_graph):
    panel = dict(panel)
    panel["latitude"] = node_df["latitude"].to_numpy()
    panel["longitude"] = node_df["longitude"].to_numpy()
    moran, by_month, dist = spatial_summary(panel, cowin_graph)
    corr, rho, pvalue = correlogram(panel["rain"], panel["observed"], dist)
    corr["spearman_rho_wet_vs_distance"] = rho
    corr["spearman_p"] = pvalue
    lag = lead_lag(panel["rain"], panel["observed"], cowin_graph["i"], cowin_graph["j"])
    save_table(moran, "moran_overall.csv")
    save_table(by_month, "moran_by_month.csv")
    save_table(corr, "correlogram.csv")
    save_table(pd.DataFrame([lag]), "leadlag.csv")
    print("correlogram Spearman rho", round(rho, 3), "p", pvalue)
    print("lead-lag", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in lag.items()})

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].bar(by_month["month"], by_month["mean_morans_i"], color="#4472c4")
    ax[0].set_xlabel("month")
    ax[0].set_ylabel("Moran's I")
    ax[0].set_title("Spatial autocorrelation of hourly rain")
    mid = (corr["distance_lo_km"] + corr["distance_hi_km"]) / 2
    ax[1].plot(mid, corr["corr_when_either_wet"], "o-", label="either station wet")
    ax[1].plot(mid, corr["corr_all_hours"], "s--", label="all overlapping hours")
    ax[1].set_xlabel("distance (km)")
    ax[1].set_ylabel("mean pairwise correlation")
    ax[1].set_title("CoWIN rainfall correlogram")
    ax[1].legend()
    save_fig(fig, "moran_and_correlogram.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    for a, b in zip(cowin_graph["i"], cowin_graph["j"]):
        ax.plot(
            [node_df["longitude"].iloc[a], node_df["longitude"].iloc[b]],
            [node_df["latitude"].iloc[a], node_df["latitude"].iloc[b]],
            color="0.7", lw=0.8, zorder=1,
        )
    ax.scatter(node_df["longitude"], node_df["latitude"], c=node_df["degree"], cmap="viridis", s=40, zorder=2)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title("CoWIN station graph (colour = degree)")
    save_fig(fig, "cowin_graph_map.png")
    plt.close(fig)

    cedd = _cedd_correlogram(cedd_nodes, cedd_graph)
    return {"moran": moran, "correlogram": corr, "leadlag": lag, "cedd": cedd, "spearman_rho": rho}


def _cedd_correlogram(nodes, graph):
    daily = load("cedd/cedd_daily_rainfall.parquet")
    daily["station_id"] = daily["station_id"].map(clean_id)
    daily["date"] = as_hkt(daily["date"]).dt.normalize()
    daily["rain"] = pd.to_numeric(daily["rain_mm_1d"], errors="coerce")
    ids = nodes["station_id"].astype(str).tolist()
    pivot = daily.pivot_table(index="date", columns="station_id", values="rain", aggfunc="mean")
    pivot = pivot.reindex(columns=ids)
    rain = pivot.to_numpy(dtype=float)
    observed = np.isfinite(rain)
    dist = pairwise_xy_km(nodes["easting"].to_numpy(), nodes["northing"].to_numpy())
    corr, rho, pvalue = correlogram(rain, observed, dist, bins=(0, 5, 10, 20, 40, 80))
    corr["spearman_rho_wet_vs_distance"] = rho
    corr["spearman_p"] = pvalue
    save_table(corr, "cedd_correlogram.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    east = nodes["easting"].to_numpy() / 1000.0
    north = nodes["northing"].to_numpy() / 1000.0
    for a, b in zip(graph["i"], graph["j"]):
        ax[0].plot([east[a], east[b]], [north[a], north[b]], color="0.75", lw=0.6)
    ax[0].scatter(east, north, s=18, c="#ed7d31")
    ax[0].set_xlabel("easting (km)")
    ax[0].set_ylabel("northing (km)")
    ax[0].set_title("CEDD daily-gauge graph")
    mid = (corr["distance_lo_km"] + corr["distance_hi_km"]) / 2
    ax[1].plot(mid, corr["corr_when_either_wet"], "o-", color="#ed7d31")
    ax[1].set_xlabel("distance (km)")
    ax[1].set_ylabel("correlation on wet pairs")
    ax[1].set_title("CEDD daily correlogram")
    save_fig(fig, "cedd_graph_and_correlogram.png")
    plt.close(fig)
    print("CEDD correlogram Spearman rho", round(rho, 3))
    return corr
