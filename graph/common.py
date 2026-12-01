"""Shared paths, Hugging Face cache, splits, and rare-event metrics."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GRAPH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = GRAPH_DIR.parent
CACHE = GRAPH_DIR / "hf_cache"
OUT = GRAPH_DIR / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
SCORES = OUT / "scores"
for _d in (OUT, FIG, TAB, SCORES):
    _d.mkdir(parents=True, exist_ok=True)

REPO_ID = "NotASI/COMP3522-HKO"
START = "2023-01-01"
END = "2025-12-31 23:00"
TRAIN_END = "2024-07-01"
VAL_END = "2025-01-01"
WET_MONTHS = {4, 5, 6, 7, 8, 9}
AMBER_MM = 30.0
RED_MM = 50.0
BLACK_MM = 70.0
K_NEIGHBORS = 4
MAX_EDGE_KM = 8.0
ALERT_RATES = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5]
LAGS = (0, 1, 3, 6, 12)
LEADS = (1, 3, 6, 12)
WARNING_HORIZONS = (3, 6, 12)

HF_FILES = [
    "cowin/cowin_hourly_rainfall.parquet",
    "cowin/cowin_stations.parquet",
    "cowin/cowin_labels_rainstorm_hourly.csv",
    "cedd/cedd_daily_rainfall.parquet",
    "cedd/cedd_stations.csv",
    "hko/stations.csv",
    "hko/hko_daily_temp_wide.csv",
    "hko/hko_fnd_archive.csv",
    "hko/labels_warning_windows.csv",
    "open_meteo/om_historical_weather_hourly.parquet",
]


def hourly_index():
    return pd.date_range(START, END, freq="h")


def ensure_cache():
    missing = [rel for rel in HF_FILES if not (CACHE / rel).exists()]
    if not missing:
        print("HF cache ready at", CACHE)
        return CACHE
    from huggingface_hub import snapshot_download

    print("downloading", len(missing), "files from", REPO_ID)
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(CACHE),
        allow_patterns=HF_FILES,
    )
    still = [rel for rel in HF_FILES if not (CACHE / rel).exists()]
    if still:
        raise FileNotFoundError("missing after download: " + ", ".join(still))
    return CACHE


def load(rel):
    path = CACHE / rel
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def as_hkt(series):
    """Processed timestamps are Hong Kong time. Keep naive clocks as HKT."""
    parsed = pd.to_datetime(series, errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert("Asia/Hong_Kong").dt.tz_localize(None)
    return parsed


def clean_id(value):
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def wet_season(month):
    month = np.asarray(month)
    return np.isin(month, list(WET_MONTHS))


def split_names(times):
    times = pd.DatetimeIndex(times)
    names = np.full(len(times), "drop", dtype=object)
    names[times < TRAIN_END] = "train"
    names[(times >= TRAIN_END) & (times < VAL_END)] = "val"
    names[times >= VAL_END] = "test"
    return names


def rare_event_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    hits = int(((y_true == 1) & (y_pred == 1)).sum())
    misses = int(((y_true == 1) & (y_pred == 0)).sum())
    false_alarms = int(((y_true == 0) & (y_pred == 1)).sum())
    correct = int(((y_true == 0) & (y_pred == 0)).sum())
    n = hits + misses + false_alarms + correct
    pod = hits / (hits + misses) if (hits + misses) > 0 else np.nan
    far = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else np.nan
    csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else np.nan
    h_rand = (hits + misses) * (hits + false_alarms) / n if n > 0 else 0.0
    denom = hits + misses + false_alarms - h_rand
    ets = (hits - h_rand) / denom if denom > 0 else np.nan
    fbias = (hits + false_alarms) / (hits + misses) if (hits + misses) > 0 else np.nan
    acc = (hits + correct) / n if n > 0 else np.nan
    return {
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "correct_rejections": correct,
        "POD": pod,
        "FAR": far,
        "CSI": csi,
        "ETS": ets,
        "frequency_bias": fbias,
        "accuracy": acc,
        "base_rate": (hits + misses) / n if n > 0 else np.nan,
    }


def tune_threshold(y_val, scores):
    y_val = np.asarray(y_val).astype(int)
    scores = np.asarray(scores, dtype=float)
    ok = np.isfinite(scores)
    y_val, scores = y_val[ok], scores[ok]
    if len(scores) == 0 or y_val.sum() == 0:
        return 0.5, np.nan
    best_t, best_score = 0.5, -1.0
    for rate in ALERT_RATES:
        threshold = float(np.quantile(scores, 1 - rate))
        metrics = rare_event_metrics(y_val, (scores >= threshold).astype(int))
        score = metrics["CSI"]
        if np.isfinite(score) and score > best_score:
            best_score, best_t = score, threshold
    return best_t, best_score


def pr_auc(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    ok = np.isfinite(scores)
    y_true, scores = y_true[ok], scores[ok]
    if len(y_true) == 0 or y_true.min() == y_true.max():
        return np.nan
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y_true, scores))


def score_predictions(y_true, scores, y_val, scores_val, threshold=None):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(scores)
    y_true = y_true[ok].astype(int)
    scores = scores[ok]
    if threshold is None:
        threshold, _ = tune_threshold(y_val, scores_val)
    pred = (scores >= threshold).astype(int)
    metrics = rare_event_metrics(y_true, pred)
    metrics["PR_AUC"] = pr_auc(y_true, scores)
    metrics["threshold"] = threshold
    return metrics


def pairwise_haversine_km(lat, lon):
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r)[:, None] * np.cos(lat_r)[None, :] * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def pairwise_xy_km(east_m, north_m):
    east = np.asarray(east_m, dtype=float)
    north = np.asarray(north_m, dtype=float)
    dx = (east[:, None] - east[None, :]) / 1000.0
    dy = (north[:, None] - north[None, :]) / 1000.0
    return np.hypot(dx, dy)


def save_table(df, name):
    path = TAB / name
    df.to_csv(path, index=False)
    print("saved table", path)
    return path


def save_fig(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print("saved figure", path)
    return path


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["figure.figsize"] = (9, 5)
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    return plt


def connected_components(n, ii, jj):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(ii, jj):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    labels = [find(i) for i in range(n)]
    remap = {old: new for new, old in enumerate(sorted(set(labels)))}
    labels = [remap[x] for x in labels]
    return len(remap), np.asarray(labels, dtype=int)


if __name__ == "__main__":
    ensure_cache()
