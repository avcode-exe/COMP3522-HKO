"""Leakage-safe station-hour panel. Features at t use rainfall at or before t."""

import numpy as np
import pandas as pd

from graph.common import (
    AMBER_MM,
    BLACK_MM,
    LAGS,
    RED_MM,
    as_hkt,
    clean_id,
    hourly_index,
    load,
    pairwise_haversine_km,
    wet_season,
)


def threshold_flags(rain, observed):
    """Amber / red / black. Missing QC stays NaN and is never treated as zero rain."""
    rain = np.asarray(rain, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    out = []
    for thr in (AMBER_MM, RED_MM, BLACK_MM):
        flag = np.full(rain.shape, np.nan, dtype=float)
        flag[observed] = (rain[observed] >= thr).astype(float)
        out.append(flag)
    return out


def neighbor_stats(values, observed, adj):
    """Weighted mean and max of neighbors. Missing neighbors send nothing."""
    values = np.asarray(values, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    adj = np.asarray(adj, dtype=float)
    filled = np.where(observed, np.nan_to_num(values, nan=0.0), 0.0)
    obs = observed.astype(float)
    numer = filled @ adj.T
    denom = obs @ adj.T
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.divide(numer, denom, out=np.full(numer.shape, np.nan), where=denom > 0)
    n = values.shape[1]
    neighs = [np.flatnonzero(adj[i] > 0) for i in range(n)]
    maximum = np.full(values.shape, np.nan, dtype=float)
    for i, js in enumerate(neighs):
        if len(js) == 0:
            continue
        block = np.where(observed[:, js], values[:, js], np.nan)
        finite = np.isfinite(block)
        filled_block = np.where(finite, block, -np.inf)
        row_max = filled_block.max(axis=1)
        row_max[~finite.any(axis=1)] = np.nan
        maximum[:, i] = row_max
    return mean, maximum


def shift_back(arr, lag):
    arr = np.asarray(arr, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    lag = int(lag)
    if lag == 0:
        return arr.copy()
    if lag >= arr.shape[0]:
        return out
    out[lag:] = arr[:-lag]
    return out


def shift_forward(arr, lead):
    """Value at the label time, aligned to the decision time. Tail is NaN."""
    arr = np.asarray(arr, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    lead = int(lead)
    if lead == 0:
        return arr.copy()
    if lead >= arr.shape[0]:
        return out
    out[:-lead] = arr[lead:]
    return out


def graph_feature_names(use_neighbors=True):
    names = []
    for lag in LAGS:
        names.append("own_lag{}".format(lag))
    if use_neighbors:
        for lag in LAGS:
            names.append("neigh_mean_lag{}".format(lag))
        for lag in LAGS:
            names.append("neigh_max_lag{}".format(lag))
    names.extend(["observed", "hour_sin", "hour_cos", "wet", "om_precip", "om_rh", "om_wind", "om_pressure_d3"])
    return names


def row_nanmax(arr, axis=1):
    finite = np.isfinite(arr)
    filled = np.where(finite, arr, -np.inf)
    reduced = filled.max(axis=axis)
    reduced[~finite.any(axis=axis)] = np.nan
    return reduced


def feature_cube(rain, observed, adj, times, lead, om=None, use_neighbors=True, label=None):
    """Design cube X[t, station, feature] for a decision at t and a label at t+lead.

    Calendar fields use the target hour, which is known ahead. Rainfall fields
    are lagged from t backward only.
    """
    rain = np.asarray(rain, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    times = pd.DatetimeIndex(times)
    t_len, n = rain.shape
    neigh_mean, neigh_max = neighbor_stats(rain, observed, adj)
    if label is None:
        label, _, _ = threshold_flags(rain, observed)
    columns = []
    for lag in LAGS:
        columns.append(shift_back(rain, lag))
    if use_neighbors:
        for lag in LAGS:
            columns.append(shift_back(neigh_mean, lag))
        for lag in LAGS:
            columns.append(shift_back(neigh_max, lag))
    columns.append(observed.astype(float))

    target_index = np.arange(t_len) + int(lead)
    in_range = target_index < t_len
    hour = np.full(t_len, np.nan)
    month = np.full(t_len, np.nan)
    hour[in_range] = times[target_index[in_range]].hour
    month[in_range] = times[target_index[in_range]].month
    columns.append(np.sin(2 * np.pi * hour / 24.0)[:, None] * np.ones((1, n)))
    columns.append(np.cos(2 * np.pi * hour / 24.0)[:, None] * np.ones((1, n)))
    wet = np.full(t_len, np.nan)
    wet[in_range] = wet_season(month[in_range]).astype(float)
    columns.append(wet[:, None] * np.ones((1, n)))

    if om is None:
        om = np.full((t_len, n, 4), np.nan, dtype=float)
    for f in range(4):
        columns.append(om[:, :, f])
    x = np.stack(columns, axis=-1)
    y = shift_forward(np.asarray(label, dtype=float), lead)
    return x, y


def _pivot_rain(hourly, station_ids):
    df = hourly.copy()
    df["station_id"] = df["station_id"].map(clean_id)
    df["time"] = as_hkt(df["obs_time_hkt"])
    df["rain"] = pd.to_numeric(df["rain_mm_1h"], errors="coerce")
    df["qc"] = df["qcscore"].astype(str)
    df = df[df["station_id"].isin(station_ids)]
    df["_g"] = (df["qc"] == "G").astype(int)
    df = df.sort_values("_g").drop_duplicates(["station_id", "time"], keep="last")
    idx = hourly_index()
    rain = df.pivot(index="time", columns="station_id", values="rain").reindex(index=idx, columns=station_ids)
    qc = df.pivot(index="time", columns="station_id", values="qc").reindex(index=idx, columns=station_ids)
    rain_np = rain.to_numpy(dtype=float)
    observed = (qc.to_numpy(dtype=object) == "G") & np.isfinite(rain_np)
    rain_np = np.where(observed, rain_np, np.nan)
    return idx, rain_np, observed


def _territory_labels(idx):
    lab = load("cowin/cowin_labels_rainstorm_hourly.csv")
    lab["time"] = as_hkt(lab["hour_end_hkt"])
    lab = lab.drop_duplicates("time").set_index("time").reindex(idx)
    out = {}
    for name in ("any_station_amber", "any_station_red", "any_station_black"):
        out[name] = lab[name].map({True: 1, False: 0, "True": 1, "False": 0}).astype(float).to_numpy()
    return out


def _warning_labels(idx, horizon=3):
    """1 if HKO issues a rainstorm warning in the next `horizon` hours after the anchor hour."""
    warn = load("hko/labels_warning_windows.csv")
    warn["time"] = as_hkt(warn["anchor_time_hkt"])
    warn = warn.drop_duplicates("time").set_index("time").reindex(idx)
    return pd.to_numeric(warn["label_warning_{}h".format(int(horizon))], errors="coerce").to_numpy(dtype=float)


def _open_meteo_for_nodes(idx, lat, lon):
    om = load("open_meteo/om_historical_weather_hourly.parquet")
    om["time"] = as_hkt(om["time_hkt"])
    om["station_id"] = om["station_id"].map(clean_id)
    sites = om.groupby("station_id", as_index=False)[["latitude", "longitude"]].first()
    dist = pairwise_haversine_km(
        np.concatenate([lat, sites["latitude"].to_numpy()]),
        np.concatenate([lon, sites["longitude"].to_numpy()]),
    )
    n = len(lat)
    nearest = dist[:n, n:].argmin(axis=1)
    site_ids = sites["station_id"].tolist()
    cols = ["precipitation", "relative_humidity_2m", "wind_speed_10m", "surface_pressure"]
    wide = {}
    for col in cols:
        pivot = om.pivot_table(index="time", columns="station_id", values=col, aggfunc="mean")
        pivot = pivot.reindex(index=idx, columns=site_ids)
        wide[col] = pivot.to_numpy(dtype=float)
    pressure = wide["surface_pressure"]
    d3 = np.full_like(pressure, np.nan)
    d3[3:] = pressure[3:] - pressure[:-3]
    stacked = np.stack([
        wide["precipitation"],
        wide["relative_humidity_2m"],
        wide["wind_speed_10m"],
        d3,
    ], axis=-1)
    return stacked[:, nearest, :]


def build_panel(node_df, adj):
    station_ids = node_df["station_id"].astype(str).tolist()
    hourly = load("cowin/cowin_hourly_rainfall.parquet")
    idx, rain, observed = _pivot_rain(hourly, station_ids)
    amber, red, black = threshold_flags(rain, observed)
    territory = _territory_labels(idx)
    derived_any = np.where(observed.any(axis=1), row_nanmax(np.where(observed, amber, np.nan), axis=1), np.nan)
    both = np.isfinite(derived_any) & np.isfinite(territory["any_station_amber"])
    agreement = float((derived_any[both] == territory["any_station_amber"][both]).mean()) if both.any() else np.nan
    om = _open_meteo_for_nodes(idx, node_df["latitude"].to_numpy(), node_df["longitude"].to_numpy())
    panel = {
        "times": idx,
        "station_ids": station_ids,
        "rain": rain,
        "observed": observed,
        "amber": amber,
        "red": red,
        "black": black,
        "territory": territory,
        "warning_3h": _warning_labels(idx, 3),
        "warnings": {h: _warning_labels(idx, h) for h in (3, 6, 12)},
        "om": om,
        "adj": np.asarray(adj, dtype=float),
        "label_agreement_amber": agreement,
        "n_label_hours_compared": int(both.sum()),
    }
    print("panel", rain.shape, "QC=G fraction", round(float(observed.mean()), 3),
          "amber agreement vs published", round(agreement, 4))
    return panel
