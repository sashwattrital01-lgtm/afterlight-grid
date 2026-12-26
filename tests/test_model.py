"""tests/test_model.py"""

import numpy as np
import pandas as pd
import pytest

from afterlight import model


def evening(date, slope):
    return pd.DataFrame(
        {"date": date, "hour": range(14, 23), "net_mw": np.arange(9) * float(slope)}
    )


def test_signed_ramp_and_earliest_tied_window():
    rows = evening("2024-01-02", -2).iloc[::-1]
    result = model.daily_targets(rows).iloc[0]
    assert tuple(result[["actual_mw", "start_hour", "end_hour"]]) == (-6, 14, 17)
    rows = evening("2024-01-03", 0)
    rows.loc[rows.hour == 22, "net_mw"] = 13
    assert tuple(model.daily_targets(rows).iloc[0]) == (13, 19, 22)


@pytest.mark.parametrize("hour", range(14, 23))
@pytest.mark.parametrize("absent", [False, True])
def test_every_evening_hour_required(hour, absent):
    rows = evening("2024-01-08", 2)
    if absent:
        rows = rows[rows.hour != hour]
    else:
        rows.loc[rows.hour == hour, "net_mw"] = np.nan
    assert model.daily_targets(rows).empty


def test_calendar_gaps_and_information_cutoff():
    day = pd.Timestamp("2024-01-08")
    dates = pd.DatetimeIndex([day])
    offsets = [28, 21, 13, 8, 7, 6, 0, -1]
    history = pd.Series(
        [10, 20, 500, 600, 30, 700, 800, 900],
        index=[day - pd.Timedelta(days=k) for k in offsets],
    )
    x = model.features(history, dates)
    assert x.iloc[0]["weeks_observed"] == 3
    assert x.iloc[0]["baseline_mw"] == 30
    assert x.iloc[0]["weekly_median_mw"] == 20
    assert x.iloc[0]["weekly_mad_mw"] == 10
    cutoff = day - pd.Timedelta(days=7)
    pd.testing.assert_frame_equal(x, model.features(history[history.index <= cutoff], dates))
    assert np.isnan(model.features(history.drop(cutoff), dates).iloc[0]["baseline_mw"])


def test_frozen_fit_crossing_and_exclusion_accounting(monkeypatch):
    fits = []

    class CrossedRegressor:
        def __init__(self, *, alpha, **kwargs):
            self.alpha = alpha

        def fit(self, x, y):
            fits.append(y.index.tolist())
            return self

        def predict(self, x):
            return np.full(len(x), {0.1: 3, 0.5: 1, 0.9: 2}[self.alpha])

    monkeypatch.setattr(model, "GradientBoostingRegressor", CrossedRegressor)
    days = [
        "2023-12-18",
        "2023-12-19",
        "2023-12-25",
        "2023-12-26",
        "2024-01-01",
        "2024-01-03",
        "2024-12-25",
        "2025-01-01",
    ]
    rows, metrics = model.backtest(pd.concat([evening(day, 1) for day in days]))
    assert fits == [[pd.Timestamp("2023-12-25")]] * 3
    assert list(rows.columns) == model.COLUMNS
    assert list(rows.date) == ["2024-01-01", "2025-01-01"]
    assert list(rows.split) == ["validation", "test"]
    np.testing.assert_array_equal(rows[model.PREDICTIONS], [[4, 5, 6], [4, 5, 6]])
    assert metrics["splits"]["train"]["exclusions"]["fit_embargo"] == 6
    assert metrics["splits"]["validation"]["exclusions"]["missing_d_minus_7"] == 2
    for stats in metrics["splits"].values():
        assert stats["n"] + sum(stats["exclusions"].values()) == stats["calendar_days"]


def test_paired_metrics_and_inclusive_interval():
    rows = pd.DataFrame(
        {
            "actual_mw": [0, 10, 13],
            "baseline_mw": [3, 4, 7],
            "p10_mw": [0, 0, 0],
            "p50_mw": [4, 4, 4],
            "p90_mw": [10, 10, 10],
        }
    )
    stats = model.score(rows)
    assert stats["mae_mw"] == pytest.approx(19 / 3)
    assert stats["baseline_mae_mw"] == 5
    assert stats["coverage"] == pytest.approx(2 / 3)
    assert stats["mean_width_mw"] == 10
    assert stats["p90_misses"] == 1
    assert stats["pinball_mw"] == pytest.approx(
        {"p10_mw": 2.3 / 3, "p50_mw": 9.5 / 3, "p90_mw": 3.7 / 3}
    )
