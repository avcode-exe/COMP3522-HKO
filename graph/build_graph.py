"""Undirected station graphs from geography only (no rainfall fitting)."""

import numpy as np
import pandas as pd

from graph.common import (
    K_NEIGHBORS,
    MAX_EDGE_KM,
    clean_id,
    connected_components,
    load,
    pairwise_haversine_km,
    pairwise_xy_km,
    save_table,
)


def edges_from_distance(dist, k=K_NEIGHBORS, max_dist=MAX_EDGE_KM):
    """Mutual k-NN plus every pair closer than max_dist. No self-loops.

    Weights are a Gaussian kernel. sigma is the median undirected edge length,
    fixed from the distance matrix, not from rainfall.
    """
    dist = np.asarray(dist, dtype=float).copy()
    n = dist.shape[0]
    if dist.shape != (n, n):
        raise ValueError("distance matrix must be square")
    np.fill_diagonal(dist, np.inf)
    connect = np.zeros((n, n), dtype=bool)
    if k > 0 and n > 1:
        kk = min(int(k), n - 1)
        knn = np.argpartition(dist, kk - 1, axis=1)[:, :kk]
        is_knn = np.zeros((n, n), dtype=bool)
        rows = np.repeat(np.arange(n), kk)
        is_knn[rows, knn.reshape(-1)] = True
        connect |= is_knn & is_knn.T
    close = np.isfinite(dist) & (dist <= max_dist)
    np.fill_diagonal(close, False)
    connect |= close
    connect = np.logical_or(connect, connect.T)
    np.fill_diagonal(connect, False)

    ii, jj = np.where(np.triu(connect, 1))
    distances = dist[ii, jj].astype(float)
    if len(distances) == 0:
        return {
            "i": ii,
            "j": jj,
            "distance": distances,
            "weight": np.array([], dtype=float),
            "sigma": np.nan,
            "adj": np.zeros((n, n), dtype=float),
            "n_components": n,
            "component": np.arange(n),
        }
    finite = distances[np.isfinite(distances)]
    sigma = float(np.median(finite)) if len(finite) else np.nan
    if not np.isfinite(sigma) or sigma <= 0:
        weights = np.ones(len(distances), dtype=float)
        sigma = float(np.mean(finite)) if len(finite) else 1.0
    else:
        weights = np.exp(-(distances ** 2) / (2.0 * sigma ** 2))
    adj = np.zeros((n, n), dtype=float)
    adj[ii, jj] = weights
    adj[jj, ii] = weights
    n_comp, comp = connected_components(n, ii, jj)
    return {
        "i": ii,
        "j": jj,
        "distance": distances,
        "weight": weights,
        "sigma": sigma,
        "adj": adj,
        "n_components": n_comp,
        "component": comp,
    }


def _latest_metadata(stations, id_col="station_id"):
    meta = stations.copy()
    meta[id_col] = meta[id_col].map(clean_id)
    if "year" in meta.columns:
        meta["_year"] = pd.to_numeric(meta["year"], errors="coerce").fillna(-1)
    else:
        meta["_year"] = 0
    meta = meta.sort_values("_year")
    return meta.groupby(id_col, as_index=False).tail(1)


def build_cowin_graph():
    hourly = load("cowin/cowin_hourly_rainfall.parquet")
    stations = load("cowin/cowin_stations.parquet")
    hourly_ids = sorted({clean_id(x) for x in hourly["station_id"].unique()})
    meta = stations.copy()
    meta["station_id"] = meta["station_id"].map(clean_id)
    meta["latitude"] = pd.to_numeric(meta["latitude"], errors="coerce")
    meta["longitude"] = pd.to_numeric(meta["longitude"], errors="coerce")
    meta["elevation"] = pd.to_numeric(meta.get("elevation"), errors="coerce")
    located = meta.dropna(subset=["latitude", "longitude"])
    latest = _latest_metadata(located)
    latest = latest.set_index("station_id")
    kept, dropped = [], []
    for sid in hourly_ids:
        if sid not in latest.index:
            dropped.append(sid)
            continue
        kept.append(sid)
    nodes = latest.loc[kept].reset_index()
    dist = pairwise_haversine_km(nodes["latitude"].to_numpy(), nodes["longitude"].to_numpy())
    graph = edges_from_distance(dist)
    degree = (graph["adj"] > 0).sum(axis=1).astype(int)
    node_df = pd.DataFrame({
        "station_id": nodes["station_id"].astype(str).tolist(),
        "station_name": nodes["station_name"].astype(str).tolist(),
        "latitude": nodes["latitude"].to_numpy(),
        "longitude": nodes["longitude"].to_numpy(),
        "elevation": nodes["elevation"].to_numpy(),
        "metadata_year": nodes["_year"].to_numpy(),
        "degree": degree,
        "component": graph["component"],
    })
    edge_df = pd.DataFrame({
        "station_id_a": node_df["station_id"].to_numpy()[graph["i"]],
        "station_id_b": node_df["station_id"].to_numpy()[graph["j"]],
        "distance_km": graph["distance"],
        "weight": graph["weight"],
    }).sort_values(["distance_km", "station_id_a", "station_id_b"])
    summary = {
        "graph": "cowin",
        "n_hourly_stations": len(hourly_ids),
        "n_nodes": len(node_df),
        "n_dropped_no_coords": len(dropped),
        "dropped_station_ids": ",".join(dropped),
        "n_edges": len(edge_df),
        "n_components": int(graph["n_components"]),
        "sigma_km": graph["sigma"],
        "median_degree": float(np.median(degree)) if len(degree) else np.nan,
        "max_degree": int(degree.max()) if len(degree) else 0,
        "k": K_NEIGHBORS,
        "max_edge_km": MAX_EDGE_KM,
    }
    save_table(node_df, "graph_nodes.csv")
    save_table(edge_df, "graph_edges.csv")
    save_table(pd.DataFrame([summary]), "graph_summary.csv")
    print("CoWIN graph nodes", summary["n_nodes"], "edges", summary["n_edges"],
          "components", summary["n_components"], "sigma_km", round(summary["sigma_km"], 3))
    if dropped:
        print("dropped stations without coordinates:", ",".join(dropped))
    return node_df, edge_df, graph, summary


def build_cedd_graph():
    stations = load("cedd/cedd_stations.csv")
    stations = stations.dropna(subset=["easting", "northing"]).copy()
    stations["station_id"] = stations["station_id"].map(clean_id)
    stations = stations.drop_duplicates("station_id")
    dist = pairwise_xy_km(stations["easting"].to_numpy(), stations["northing"].to_numpy())
    graph = edges_from_distance(dist)
    degree = (graph["adj"] > 0).sum(axis=1).astype(int)
    node_df = pd.DataFrame({
        "station_id": stations["station_id"].astype(str).tolist(),
        "station_name": stations["station_name"].astype(str).tolist(),
        "easting": stations["easting"].to_numpy(),
        "northing": stations["northing"].to_numpy(),
        "degree": degree,
        "component": graph["component"],
    })
    edge_df = pd.DataFrame({
        "station_id_a": node_df["station_id"].to_numpy()[graph["i"]],
        "station_id_b": node_df["station_id"].to_numpy()[graph["j"]],
        "distance_km": graph["distance"],
        "weight": graph["weight"],
    })
    save_table(node_df, "cedd_nodes.csv")
    save_table(edge_df, "cedd_edges.csv")
    print("CEDD graph nodes", len(node_df), "edges", len(edge_df), "components", graph["n_components"])
    return node_df, edge_df, graph
