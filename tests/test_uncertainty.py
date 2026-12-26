import math

import numpy as np
import pandas as pd

from afterlight.uncertainty import analyze_split, compute_metrics, moving_block_bootstrap


def test_compute_metrics():
    actual = np.array([100.0, 200.0])
    pred = np.array([110.0, 190.0])
    baseline = np.array([105.0, 205.0])
    p10 = np.array([90.0, 180.0])
    p90 = np.array([120.0, 210.0])

    m = compute_metrics(actual, pred, baseline, p10, p90)

    # MAE model: |100-110| + |200-190| = 10+10 = 20 / 2 = 10
    assert math.isclose(m["mae_model"], 10.0)
    # MAE baseline: |100-105| + |200-205| = 5+5 = 10 / 2 = 5
    assert math.isclose(m["mae_baseline"], 5.0)
    # Diff: 5 - 10 = -5
    assert math.isclose(m["diff"], -5.0)
    # Coverage: both inside
    assert math.isclose(m["coverage"], 1.0)
    # Upper miss: none
    assert math.isclose(m["upper_miss"], 0.0)


def test_moving_block_bootstrap_basic():
    data = {
        "date": pd.date_range("2024-01-01", periods=100),
        "actual_mw": np.random.normal(12000, 2000, 100),
        "p50_mw": np.random.normal(12000, 1800, 100),
        "baseline_mw": np.random.normal(12000, 2200, 100),
        "p10_mw": np.zeros(100),
        "p90_mw": np.zeros(100) + 20000,
    }
    df = pd.DataFrame(data)

    # Test with block size 7
    results = moving_block_bootstrap(df, block_size=7, n_replicates=100)
    assert len(results) == 100
    assert isinstance(results, np.ndarray)


def test_moving_block_bootstrap_too_small():
    data = {"actual_mw": [100, 200], "p50_mw": [110, 190], "baseline_mw": [105, 205]}
    df = pd.DataFrame(data)
    results = moving_block_bootstrap(df, block_size=7, n_replicates=10)
    assert len(results) == 0


def test_analyze_split_structure():
    # Create fake data for a split with multiple seasons
    dates = pd.date_range("2024-01-01", periods=90, freq="D")
    n = len(dates)
    data = {
        "date": dates,
        "split": ["test"] * n,
        "actual_mw": np.random.normal(12000, 2000, n),
        "p50_mw": np.random.normal(12000, 1800, n),
        "baseline_mw": np.random.normal(12000, 2200, n),
        "p10_mw": np.random.normal(12000, 1500, n),
        "p90_mw": np.random.normal(12000, 1500, n) + 4000,
    }
    df = pd.DataFrame(data)
    result = analyze_split(df, n_replicates=50)

    assert result["n"] == 90
    assert len(result["seasonal"]) > 1
    assert result["boot_7"] is not None
    assert result["boot_28"] is not None
    assert "q05" in result["boot_7"]
    assert "q95" in result["boot_7"]
