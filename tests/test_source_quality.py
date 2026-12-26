"""Independent source-data validation for data/hourly.csv (offline, read-only)."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = pd.read_csv(ROOT / "data" / "hourly.csv", dtype=str, keep_default_na=False)
SOURCE = json.loads((ROOT / "data" / "source.json").read_text(encoding="utf-8"))
PACIFIC = ZoneInfo("America/Los_Angeles")
MEASURES = ["demand_mw", "solar_mw", "wind_mw", "net_mw"]
YEARS = ["2021", "2022", "2023", "2024", "2025"]


def _blank(frame: pd.DataFrame) -> pd.Series:
    return frame[MEASURES].eq("").all(axis=1)


COMPLETE = RAW[~_blank(RAW)].copy()
for _c in MEASURES:
    COMPLETE[_c] = COMPLETE[_c].astype(float)
COMPLETE["hour"] = COMPLETE["hour"].astype(int)
COMPLETE["year"] = COMPLETE["date"].str[:4]


def test_schema_and_year_coverage():
    assert list(RAW.columns) == ["date", "hour", "utc", *MEASURES]
    assert RAW["hour"].str.fullmatch(r"([0-9]|1[0-9]|2[0-3])").all()
    assert RAW["date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert sorted(RAW["date"].str[:4].unique()) == YEARS
    assert RAW["date"].min() == "2021-01-01"
    assert RAW["date"].max() == "2025-12-31"
    assert len(RAW) == SOURCE["output"]["rows"]
    assert len(COMPLETE) == SOURCE["output"]["non_null_complete_rows"]
    for year in YEARS:
        assert len(COMPLETE[COMPLETE["year"] == year]) >= 8000


def test_utc_unique_sorted_and_matches_source_bounds():
    assert len(RAW["utc"]) == len(RAW["utc"].unique())
    stamps = pd.to_datetime(RAW["utc"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)
    assert stamps.is_monotonic_increasing
    assert RAW["utc"].iloc[0] == SOURCE["output"]["utc_min"]
    assert RAW["utc"].iloc[-1] == SOURCE["output"]["utc_max"]


def test_every_row_is_pacific_local_end_hour():
    for date, hour, utc in RAW[["date", "hour", "utc"]].itertuples(index=False):
        local = datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone(PACIFIC)
        assert local.strftime("%Y-%m-%d") == date, utc
        assert local.hour == int(hour), utc


def test_dst_days_keep_both_fall_back_hours_and_skip_spring_forward():
    spring = RAW[RAW["date"] == "2025-03-09"]
    assert sorted(spring["hour"].astype(int)) == [h for h in range(24) if h != 2]
    fall = RAW[RAW["date"] == "2025-11-02"]
    assert sorted(fall["hour"].astype(int)) == sorted([*range(24), 1])
    assert fall.loc[fall["hour"].astype(int) == 1, "utc"].nunique() == 2


def test_year_boundary_day_starts_at_hour_one():
    first = RAW[RAW["date"] == "2021-01-01"]
    assert sorted(first["hour"].astype(int)) == list(range(1, 24))
    last = RAW[RAW["date"] == "2025-12-31"]
    assert sorted(last["hour"].astype(int)) == list(range(24))
    assert last["utc"].iloc[-1] == "2026-01-01T07:00:00Z"


def test_missingness_is_blank_all_components_and_propagates_to_net():
    blanks = RAW[_blank(RAW)]
    assert len(blanks) == SOURCE["output"]["missing_value_rows"]
    assert len(blanks) > 0
    assert (RAW[MEASURES].eq("").any(axis=1) == _blank(RAW)).all()
    assert COMPLETE[MEASURES].ne("").all().all()


def test_complete_rows_are_finite_and_net_equals_demand_minus_fuels():
    assert COMPLETE[MEASURES].map(math.isfinite).all().all()
    residual = COMPLETE["net_mw"] - (
        COMPLETE["demand_mw"] - COMPLETE["solar_mw"] - COMPLETE["wind_mw"]
    )
    assert residual.abs().max() <= 1e-6


def test_observed_daytime_solar_and_load_plausibility():
    for year in YEARS:
        g = COMPLETE[COMPLETE["year"] == year]
        assert g["demand_mw"].between(5_000, 80_000).all()
        midday = g[g["hour"].between(10, 14)]
        assert (midday["solar_mw"] > 0).all()
        assert midday["solar_mw"].max() > 5_000
        assert g["wind_mw"].max() > 1_000
        assert (g["wind_mw"] > 0).mean() > 0.5


def test_2025_fuel_redefinition_still_reports_nonzero_solar_and_wind():
    g = COMPLETE[COMPLETE["year"] == "2025"]
    assert (g["solar_mw"] > 0).sum() >= 1_000
    assert (g["wind_mw"] > 0).sum() >= 1_000
    midday = g[g["hour"].between(10, 14)]
    assert midday["solar_mw"].min() > 0
    assert midday["solar_mw"].max() > 5_000
