"""Shared paths, plotting setup and verification helpers for the analysis scripts.

Data is read from ``analysis/hf_cache`` (the Hugging Face mirror of ``processed/``)
unless ``COMP3522_DATA_DIR`` points somewhere else, e.g. a local ``processed/``
checkout. Run ``python analysis/recon.py`` once to populate the cache.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ANALYSIS_DIR.parent
CACHE = ANALYSIS_DIR / "hf_cache"
OUT = ANALYSIS_DIR / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
for d in (OUT, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

REPO_ID = "NotASI/COMP3522-HKO"

#: Fixed seed for every stochastic model/evaluation so reruns are identical.
#: 0 is the XGBoost default, so keeping it preserves the published Task 3 results.
SEED = 0

PSR_ORDER = {"Low": 1, "Medium Low": 2, "Medium": 3, "Medium High": 4, "High": 5}
WET_MONTHS = {4, 5, 6, 7, 8, 9}


#: Directory the tables are read from; COMP3522_DATA_DIR overrides the cache.
#: Relative overrides resolve against the repository root (run_all.py runs its
#: children from analysis/), absolute paths are used as given.
_override = os.environ.get("COMP3522_DATA_DIR", "").strip()
DATA_DIR = (PROJECT_ROOT / Path(_override).expanduser()) if _override else CACHE


def load(rel):
    """Read a table from the analysis data directory, with an actionable error."""
    path = DATA_DIR / rel
    if not path.exists():
        raise FileNotFoundError(
            "missing analysis table: {}\n"
            "Populate the cache with `python analysis/recon.py`, or set "
            "COMP3522_DATA_DIR to a processed/ directory containing hko/, cowin/ "
            "and open_meteo/.".format(path)
        )
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def as_hkt(s):
    return pd.to_datetime(s, errors="coerce", utc=True).dt.tz_convert("Asia/Hong_Kong").dt.tz_localize(None)


def wet_season(month_series):
    return month_series.isin(WET_MONTHS)


def rare_event_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    H = int(((y_true == 1) & (y_pred == 1)).sum())
    M = int(((y_true == 1) & (y_pred == 0)).sum())
    F = int(((y_true == 0) & (y_pred == 1)).sum())
    C = int(((y_true == 0) & (y_pred == 0)).sum())
    N = H + M + F + C
    pod = H / (H + M) if (H + M) > 0 else np.nan
    far = F / (H + F) if (H + F) > 0 else np.nan
    csi = H / (H + M + F) if (H + M + F) > 0 else np.nan
    h_rand = (H + M) * (H + F) / N if N > 0 else 0.0
    ets = (H - h_rand) / (H + M + F - h_rand) if (H + M + F - h_rand) > 0 else np.nan
    fbias = (H + F) / (H + M) if (H + M) > 0 else np.nan
    acc = (H + C) / N if N > 0 else np.nan
    return {"hits": H, "misses": M, "false_alarms": F, "correct_rejections": C,
            "POD": pod, "FAR": far, "CSI": csi, "ETS": ets, "frequency_bias": fbias,
            "accuracy": acc, "base_rate": (H + M) / N if N > 0 else np.nan}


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
