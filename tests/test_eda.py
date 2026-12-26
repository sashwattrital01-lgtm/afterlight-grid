"""Unit tests for afterlight.eda (offline, fixture-based)."""

from __future__ import annotations

import pandas as pd
import pytest

from afterlight import eda


def _make_day(date_str: str, net_by_hour: dict[int, float]) -> list[dict[str, object]]:
    rows = []
    for hour in range(24):
        ts_pac = pd.Timestamp(f"{date_str} {hour:02d}:00:00", tz="America/Los_Angeles")
        ts_utc = ts_pac.tz_convert("UTC")
        net_val = net_by_hour.get(hour, 20000.0)
        solar_val = 0.0 if net_val is None else 5000.0
        wind_val = 0.0 if net_val is None else 1000.0
        demand_val = None if net_val is None else net_val + solar_val + wind_val
        rows.append(
            {
                "date": date_str,
                "hour": hour,
                "utc": ts_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "demand_mw": demand_val,
                "solar_mw": None if net_val is None else solar_val,
                "wind_mw": None if net_val is None else wind_val,
                "net_mw": net_val,
            }
        )
    return rows


def test_compute_daily_ramps_tie_break_earliest_and_exclusion() -> None:
    # Two windows tie at +4000: 14->17 (1000->5000) and 16->19 (3000->7000)
    tie_profile = {
        14: 1000.0,
        15: 2000.0,
        16: 3000.0,
        17: 5000.0,
        18: 5500.0,
        19: 7000.0,
        20: 7000.0,
        21: 6500.0,
        22: 6000.0,
    }
    # Missing null hour 14 must exclude date
    missing_profile = dict(tie_profile)
    missing_profile[14] = None  # type: ignore[assignment]

    rows = _make_day("2023-06-01", tie_profile) + _make_day("2023-06-02", missing_profile)
    # Drop hour 19 row on 2023-06-03 to test absent-row exclusion
    day3 = [r for r in _make_day("2023-06-03", tie_profile) if r["hour"] != 19]
    hourly = pd.DataFrame(rows + day3)

    valid, excluded = eda.compute_daily_ramps(hourly)
    assert len(valid) == 1
    assert valid.iloc[0]["date"] == "2023-06-01"
    assert valid.iloc[0]["ramp_mw"] == 4000.0
    assert valid.iloc[0]["start_hour"] == 14
    assert valid.iloc[0]["end_hour"] == 17

    assert len(excluded) == 2
    assert set(excluded["date"]) == {"2023-06-02", "2023-06-03"}
    assert set(excluded["reason"]) == {"null_net_mw", "missing_hour_row"}


def test_lag7_persistence_never_shifts_across_hole() -> None:
    daily = pd.DataFrame(
        [
            {"date": "2023-01-01", "ramp_mw": 1000.0},
            # 2023-01-08 is missing, so 2023-01-15 must NOT fall back to 2023-01-01
            {"date": "2023-01-15", "ramp_mw": 2000.0},
            # 2023-01-22 matches 2023-01-15 exactly (calendar D-7)
            {"date": "2023-01-22", "ramp_mw": 2500.0},
        ]
    )
    res = eda.evaluate_lag7_persistence(daily)
    assert res["n_total"] == 3
    assert res["n_matched"] == 1
    assert res["n_missing_lag"] == 2
    assert res["mae_mw"] == 500.0
    assert res["bias_mw"] == 500.0


def test_analysis_keeps_2025_test_targets_out_of_report() -> None:
    def _profile(base: float, rise: float) -> dict[int, float]:
        return {
            14: base,
            15: base,
            16: base,
            17: base + rise,
            18: base + rise,
            19: base + rise,
            20: base,
            21: base,
            22: base,
        }

    # Include distinctive sentinel ramp in 2025 that must NOT appear in rendered markdown
    rows = (
        _make_day("2021-01-10", _profile(10000.0, 5000.0))
        + _make_day("2022-04-10", _profile(10000.0, 6000.0))
        + _make_day("2023-07-10", _profile(10000.0, 7000.0))
        + _make_day("2024-10-10", _profile(10000.0, 8000.0))
        + _make_day("2025-05-10", _profile(10000.0, 99999.0))
    )
    hourly = pd.DataFrame(rows)
    results = eda.compute_analysis(hourly)
    assert results["test_integrity_only"]["valid_days"] == 1
    assert "99999" not in str(results["test_integrity_only"])

    md = eda.render_markdown(results)
    assert "99,999" not in md
    assert "99999" not in md
    assert "integrity gate only" in md


def test_bootstrap_ci_is_deterministic() -> None:
    s = pd.Series([1000.0, 2000.0, 3000.0, 4000.0, 5000.0])
    ci1 = eda.bootstrap_ci(s, lambda x: x.mean(), n_boot=500, seed=42)
    ci2 = eda.bootstrap_ci(s, lambda x: x.mean(), n_boot=500, seed=42)
    assert ci1 == ci2
    assert ci1[0] <= s.mean() <= ci1[1]


def test_load_hourly_rejects_bad_schema(tmp_path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected hourly CSV columns"):
        eda.load_hourly(bad)
