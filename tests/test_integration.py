from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from afterlight.api import app

ROOT = Path(__file__).resolve().parents[1]
HOURLY_COLUMNS = ["date", "hour", "utc", "demand_mw", "solar_mw", "wind_mw", "net_mw"]
BACKTEST_COLUMNS = [
    "date",
    "split",
    "actual_mw",
    "p10_mw",
    "p50_mw",
    "p90_mw",
    "baseline_mw",
    "start_hour",
    "end_hour",
]
TOLERANCE_MW = 0.01


@pytest.fixture(scope="module")
def tables():
    hourly_path = ROOT / "data" / "hourly.csv"
    backtest_path = ROOT / "data" / "backtest.csv"
    assert hourly_path.is_file(), "expected checked-in data/hourly.csv"
    assert backtest_path.is_file(), "expected checked-in data/backtest.csv"
    hourly = pd.read_csv(hourly_path)
    hourly["date"] = pd.to_datetime(hourly["date"])
    hourly["utc"] = pd.to_datetime(hourly["utc"], utc=True)
    backtest = pd.read_csv(backtest_path, parse_dates=["date"])
    return hourly, backtest


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _daily_ramp(rows):
    rows = rows.dropna(subset=["net_mw"])
    hours = rows["hour"].astype(int)
    # The target requires a complete 14–22 local-hour window.
    if any((hours == hour).sum() != 1 for hour in range(14, 23)):
        return None
    net = dict(zip(hours, rows["net_mw"].astype(float)))
    candidates = [(net[end] - net[end - 3], end - 3, end) for end in range(17, 23)]
    return max(candidates, key=lambda item: item[0])


def _expected_summary(frame, capacity):
    actual = frame["actual_mw"].astype(float)
    gap = (actual - capacity).clip(lower=0)
    return {
        "n": len(frame),
        "mae_mw": (frame["p50_mw"] - actual).abs().mean(),
        "baseline_mae_mw": (frame["baseline_mw"] - actual).abs().mean(),
        "coverage": ((actual >= frame["p10_mw"]) & (actual <= frame["p90_mw"])).mean(),
        "exceedances": int((actual > capacity).sum()),
        "peak_mw": actual.max(),
        "mean_gap_mw": gap.mean(),
        "worst_gap_mw": gap.max(),
        "p90_misses": int((actual > frame["p90_mw"]).sum()),
    }


def _assert_summary(got, expected):
    assert got["n"] == expected["n"]
    for key, value in expected.items():
        if key != "n":
            assert got[key] == pytest.approx(value, abs=TOLERANCE_MW), key


def test_checked_in_csv_contract_targets_splits_and_weekly_baseline(tables):
    hourly, backtest = tables
    assert list(hourly.columns) == HOURLY_COLUMNS
    assert list(backtest.columns) == BACKTEST_COLUMNS
    assert set(backtest["split"]) == {"validation", "test"}
    assert (backtest.loc[backtest["date"].dt.year == 2024, "split"] == "validation").all()
    assert (backtest.loc[backtest["date"].dt.year == 2025, "split"] == "test").all()
    assert backtest["date"].dt.year.isin([2024, 2025]).all()
    assert hourly["utc"].is_monotonic_increasing
    assert hourly["hour"].between(0, 23).all()
    assert (
        hourly["net_mw"] - hourly["demand_mw"] + hourly["solar_mw"] + hourly["wind_mw"]
    ).abs().max() < 1e-6
    assert backtest[["actual_mw", "p10_mw", "p50_mw", "p90_mw", "baseline_mw"]].notna().all().all()
    assert (backtest["p10_mw"] <= backtest["p50_mw"]).all()
    assert (backtest["p50_mw"] <= backtest["p90_mw"]).all()

    targets = {day: _daily_ramp(rows) for day, rows in hourly.groupby(hourly["date"].dt.date)}
    assert backtest["date"].is_unique
    assert backtest["date"].is_monotonic_increasing
    assert len(backtest) > 0

    for row in backtest.itertuples(index=False):
        day = row.date.date()
        expected = targets[day]
        assert expected is not None, f"incomplete target date: {day}"
        rise, start_hour, end_hour = expected
        assert row.actual_mw == pytest.approx(rise, abs=TOLERANCE_MW)
        assert row.start_hour == start_hour
        assert row.end_hour == end_hour
        baseline = targets[day - timedelta(days=7)]
        assert baseline is not None, f"missing D-7 baseline: {day}"
        assert row.baseline_mw == pytest.approx(baseline[0], abs=TOLERANCE_MW)


def test_replay_defaults_filters_capacity_and_summary(client, tables):
    _, backtest = tables
    response = client.get("/api/v1/replay")
    assert response.status_code == 200
    payload = response.json()
    full = backtest.sort_values("date")
    expected_2025 = full.loc[full["date"].dt.year == 2025]
    assert [row["date"] for row in payload["rows"]] == [
        day.strftime("%Y-%m-%d") for day in expected_2025["date"]
    ]
    assert payload["capacity_mw"] == 10000
    assert payload["bounds"] == {
        "start": full["date"].min().strftime("%Y-%m-%d"),
        "end": full["date"].max().strftime("%Y-%m-%d"),
    }
    default_gap = (expected_2025["actual_mw"] - 10000).clip(lower=0).tolist()
    for row, gap in zip(payload["rows"], default_gap):
        assert row["gap_mw"] == pytest.approx(gap, abs=TOLERANCE_MW)
    _assert_summary(payload["summary"], _expected_summary(expected_2025, 10000))

    chosen = full.iloc[2:5]
    start = chosen["date"].iloc[0].strftime("%Y-%m-%d")
    end = chosen["date"].iloc[-1].strftime("%Y-%m-%d")
    capacity = 0
    filtered = client.get(
        "/api/v1/replay", params={"start": start, "end": end, "capacity_mw": capacity}
    )
    assert filtered.status_code == 200
    result = filtered.json()
    expected = full.loc[full["date"].between(chosen["date"].iloc[0], chosen["date"].iloc[-1])]
    assert [row["date"] for row in result["rows"]] == [
        day.strftime("%Y-%m-%d") for day in expected["date"]
    ]
    assert result["capacity_mw"] == capacity
    for row, actual in zip(result["rows"], expected["actual_mw"]):
        assert row["gap_mw"] == pytest.approx(max(0, actual), abs=TOLERANCE_MW)
    _assert_summary(result["summary"], _expected_summary(expected, capacity))


def test_days_health_evidence_and_invalid_replay_requests(client, tables):
    hourly, backtest = tables
    day = backtest["date"].iloc[0].strftime("%Y-%m-%d")
    response = client.get(f"/api/v1/days/{day}")
    assert response.status_code == 200
    returned = response.json()
    expected = hourly.loc[hourly["date"].dt.strftime("%Y-%m-%d") == day].sort_values("utc")
    assert returned["date"] == day
    assert len(returned["hours"]) == len(expected)
    assert (
        pd.to_datetime([hour["utc"] for hour in returned["hours"]], utc=True).tolist()
        == expected["utc"].tolist()
    )
    for item, source in zip(returned["hours"], expected.itertuples(index=False)):
        assert item["hour"] == source.hour
        for column in ("demand_mw", "solar_mw", "wind_mw", "net_mw"):
            assert item[column] == pytest.approx(getattr(source, column), abs=TOLERANCE_MW)

    assert client.get("/health").status_code == 200
    evidence = client.get("/api/v1/evidence")
    assert evidence.status_code == 200
    assert {"source", "metrics"} <= evidence.json().keys()

    last_day = backtest["date"].max().date()
    invalid_requests = [
        {"start": "not-a-date"},
        {
            "start": (last_day + timedelta(days=10)).isoformat(),
            "end": (last_day + timedelta(days=11)).isoformat(),
        },
        {"start": day, "end": (pd.Timestamp(day) - pd.Timedelta(days=1)).date().isoformat()},
        {"capacity_mw": -1},
        {"capacity_mw": 50001},
    ]
    for params in invalid_requests:
        assert client.get("/api/v1/replay", params=params).status_code >= 400
