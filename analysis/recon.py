import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from common import load_env_file  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

REPO_ID = "NotASI/COMP3522-HKO"
CACHE = Path(__file__).resolve().parent / "hf_cache"


def load(rel):
    p = CACHE / rel
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def show(rel, cols=None, n=3):
    df = load(rel)
    print("=" * 90)
    print("{}  shape={}".format(rel, df.shape))
    print("cols:", list(df.columns))
    if "dtype" in dir():
        pass
    print(df.dtypes.to_string())
    if cols:
        with pd.option_context("display.width", 200, "display.max_columns", 40):
            print(df[cols].head(n).to_string(index=False))
    print()


def main():
    load_env_file()
    CACHE.mkdir(parents=True, exist_ok=True)
    print("downloading {} -> {}".format(REPO_ID, CACHE))
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=str(CACHE))
    print("\nfiles:")
    for f in sorted(CACHE.rglob("*")):
        if f.is_file() and ".cache" not in f.parts:
            print("  {:52s} {:>8} B".format(str(f.relative_to(CACHE)), f.stat().st_size))

    show("hko/hko_fnd_archive.csv", ["issue_datetime_hkt", "target_date", "lead_time_days", "forecast_max_temp_c", "forecast_min_temp_c", "psr"])
    show("hko/hko_daily_temp_wide.csv", ["station_code", "date", "mean_temp_c", "max_temp_c", "min_temp_c"])
    show("hko/stations.csv")
    show("cowin/cowin_labels_rainstorm_hourly.csv")
    show("cowin/cowin_hourly_rainfall.parquet", ["obs_time_hkt", "station_id", "rain_mm_1h", "qcscore"])
    show("hko/labels_warning_windows.csv")
    show("hko/hko_rainstorm_warning_history.csv", ["warning_id", "warning_color", "issue_datetime_hkt", "cancel_datetime_hkt"])
    show("open_meteo/om_historical_weather_hourly.parquet", ["station_id", "time_hkt", "precipitation", "temperature_2m", "relative_humidity_2m", "surface_pressure"])

    # key distributions
    fnd = load("hko/hko_fnd_archive.csv")
    print("FND: lead_time_days values:", sorted(fnd["lead_time_days"].dropna().unique().tolist()))
    print("FND: psr values:", fnd["psr"].value_counts(dropna=False).to_dict())
    print("FND: snapshots:", fnd["issue_datetime_hkt"].nunique(), "| target dates:", fnd["target_date"].nunique())
    cowlab = load("cowin/cowin_labels_rainstorm_hourly.csv")
    print("\nCoWIN labels: hours={} amber={} red={} black={}".format(
        len(cowlab), int(cowlab["any_station_amber"].sum()), int(cowlab["any_station_red"].sum()), int(cowlab["any_station_black"].sum())))
    cow = load("cowin/cowin_hourly_rainfall.parquet")
    print("CoWIN rainfall: hours={} stations={} qc={}".format(cow["obs_time_hkt"].nunique(), cow["station_id"].nunique(), cow["qcscore"].value_counts().to_dict()))


if __name__ == "__main__":
    main()
