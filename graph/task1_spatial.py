"""Spatial dependence of territory-wide HKO temperature forecast errors."""

import numpy as np
import pandas as pd

from graph.build_graph import edges_from_distance
from graph.common import (
    as_hkt,
    clean_id,
    load,
    pairwise_haversine_km,
    save_fig,
    save_table,
    setup_matplotlib,
)
from graph.spatial_stats import morans_i_rows, permutation_pvalue

plt = setup_matplotlib()


def run_task1():
    stations = load("hko/stations.csv").copy()
    stations["temperature_station_code"] = stations["temperature_station_code"].map(clean_id)
    stations["latitude"] = pd.to_numeric(stations["latitude"], errors="coerce")
    stations["longitude"] = pd.to_numeric(stations["longitude"], errors="coerce")
    stations = stations.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
    codes = stations["temperature_station_code"].tolist()
    dist = pairwise_haversine_km(stations["latitude"].to_numpy(), stations["longitude"].to_numpy())
    graph = edges_from_distance(dist)
    degree = (graph["adj"] > 0).sum(axis=1).astype(int)
    verified = stations["coordinates_verified"].map(lambda v: str(v).strip().lower() in {"true", "1"})
    node_df = pd.DataFrame({
        "station_code": codes,
        "station_name": stations["station_name"].astype(str),
        "region": stations["region"].astype(str),
        "latitude": stations["latitude"].to_numpy(),
        "longitude": stations["longitude"].to_numpy(),
        "degree": degree,
        "component": graph["component"],
        "coordinates_verified": verified.to_numpy(),
    })
    edge_df = pd.DataFrame({
        "station_code_a": node_df["station_code"].to_numpy()[graph["i"]],
        "station_code_b": node_df["station_code"].to_numpy()[graph["j"]],
        "distance_km": graph["distance"],
        "weight": graph["weight"],
    })
    save_table(node_df.drop(columns=[]), "hko_temp_nodes.csv")
    save_table(edge_df, "hko_temp_edges.csv")

    fnd = load("hko/hko_fnd_archive.csv")
    fnd["issue_dt"] = as_hkt(fnd["issue_datetime_hkt"])
    fnd["target_dt"] = pd.to_datetime(fnd["target_date"], errors="coerce").dt.normalize()
    fnd = fnd.dropna(subset=["target_dt", "lead_time_days", "forecast_max_temp_c"])
    fnd = fnd.sort_values("issue_dt").drop_duplicates(["target_dt", "lead_time_days"], keep="last")

    temp = load("hko/hko_daily_temp_wide.csv")
    temp["station_code"] = temp["station_code"].map(clean_id)
    temp["date"] = pd.to_datetime(temp["date"], errors="coerce").dt.normalize()
    obs = temp.pivot_table(index="date", columns="station_code", values="max_temp_c", aggfunc="mean")
    obs = obs.reindex(columns=codes)

    rows = []
    bias_collect = []
    for lead, grp in fnd.groupby("lead_time_days"):
        forecast = grp.set_index("target_dt")["forecast_max_temp_c"]
        dates = obs.index.intersection(forecast.index).sort_values()
        if len(dates) == 0:
            continue
        forecast_vec = forecast.loc[dates].to_numpy(dtype=float)
        obs_mat = obs.loc[dates].to_numpy(dtype=float)
        err = forecast_vec[:, None] - obs_mat
        keep = np.isfinite(err).sum(axis=1) >= 3
        err = err[keep]
        obs_kept = obs_mat[keep]
        values = morans_i_rows(err, graph["adj"])
        obs_values = morans_i_rows(obs_kept, graph["adj"])
        both = np.isfinite(values) & np.isfinite(obs_values)
        # A territory-wide forecast is constant across stations, so after demeaning
        # I(F - obs) equals I(obs). Lead cannot move Moran's I.
        identity_gap = float(np.max(np.abs(values[both] - obs_values[both]))) if both.any() else np.nan
        if both.any() and identity_gap > 1e-6:
            raise AssertionError(
                "Moran's I of forecast error should match Moran's I of the observations; gap {}".format(identity_gap)
            )
        mean_i = float(np.nanmean(values))
        pvalue = permutation_pvalue(err, graph["adj"], mean_i, n_perm=99)
        rows.append({
            "lead_time_days": int(lead),
            "n_days": int(len(err)),
            "mean_morans_i": mean_i,
            "moran_identity_gap": identity_gap,
            "permutation_p": pvalue,
            "mean_abs_error_c": float(np.nanmean(np.abs(err))),
            "mean_error_c": float(np.nanmean(err)),
            "n_nodes": len(node_df),
            "n_edges": len(edge_df),
            "n_components": int(graph["n_components"]),
            "sigma_km": graph["sigma"],
            "coordinates_verified_any": bool(verified.any()),
        })
        bias_collect.append(np.nanmean(err, axis=0))
        print("Task 1 lead", int(lead), "Moran's I", round(mean_i, 3), "p", round(pvalue, 3))
    table = pd.DataFrame(rows).sort_values("lead_time_days")
    save_table(table, "task1_moran_by_lead.csv")
    if bias_collect:
        node_df["mean_error_c"] = np.nanmean(np.vstack(bias_collect), axis=0)
        save_table(node_df, "hko_temp_nodes.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(table["lead_time_days"], table["mean_abs_error_c"], marker="o", color="#1A2E4A")
    ax[0].set_xlabel("lead time (days)")
    ax[0].set_ylabel("mean absolute error (C)")
    ax[0].set_title("Max-temperature error by lead")
    mean_i = float(table["mean_morans_i"].mean())
    ax[0].text(
        0.03, 0.97,
        "Moran's I of the error stays {:.3f}\n(same as the observations; p = 1)".format(mean_i),
        transform=ax[0].transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="#1A2E4A"),
    )
    if "mean_error_c" in node_df.columns:
        sc = ax[1].scatter(
            node_df["longitude"], node_df["latitude"], c=node_df["mean_error_c"],
            cmap="coolwarm", s=50,
        )
        for _, rec in node_df.iterrows():
            ax[1].annotate(rec["station_code"], (rec["longitude"], rec["latitude"]), fontsize=7)
        fig.colorbar(sc, ax=ax[1], label="mean error (C)")
    for a, b in zip(graph["i"], graph["j"]):
        ax[1].plot(
            [node_df["longitude"].iloc[a], node_df["longitude"].iloc[b]],
            [node_df["latitude"].iloc[a], node_df["latitude"].iloc[b]],
            color="0.8", lw=0.7, zorder=0,
        )
    ax[1].set_xlabel("longitude")
    ax[1].set_ylabel("latitude")
    ax[1].set_title("HKO stations (coordinates unverified)")
    save_fig(fig, "task1_spatial_error.png")
    plt.close(fig)
    return table
