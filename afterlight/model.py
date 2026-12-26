"""afterlight/model.py — fixed seven-calendar-day CISO ramp backtest."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss

DATA = Path(__file__).resolve().parents[1] / "data"
CALENDAR = pd.date_range("2021-01-01", "2025-12-31", name="date")
FIT_END = pd.Timestamp("2023-12-25")
QUANTILES = (0.10, 0.50, 0.90)
PREDICTIONS = ["p10_mw", "p50_mw", "p90_mw"]
COLUMNS = ["date", "split", "actual_mw", *PREDICTIONS, "baseline_mw", "start_hour", "end_hour"]


def daily_targets(hourly):
    """Return observed targets only; a blank or absent evening hour invalidates D."""
    evening = hourly.loc[hourly["hour"].between(14, 22), ["date", "hour", "net_mw"]].copy()
    evening["date"] = pd.to_datetime(evening["date"], format="%Y-%m-%d")
    # pivot rejects duplicate evening hours; the repeated DST hour is outside this window.
    wide = evening.pivot(index="date", columns="hour", values="net_mw")
    wide = wide.reindex(columns=range(14, 23)).replace([np.inf, -np.inf], np.nan).dropna()
    levels = wide.to_numpy(dtype=float)
    rises = levels[:, 3:] - levels[:, :-3]
    best = rises.argmax(axis=1)  # ascending end hour: first maximum wins
    return pd.DataFrame(
        {
            "actual_mw": rises[np.arange(len(best)), best],
            "start_hour": 14 + best,
            "end_hour": 17 + best,
        },
        index=wide.index,
    )


def features(target, dates):
    """Exact Pacific date lookups; optional missing weeks contribute no observation."""
    weeks = pd.DataFrame(
        {lag: target.reindex(dates - pd.Timedelta(days=lag)).to_numpy() for lag in (7, 14, 21, 28)},
        index=dates,
    )
    center = weeks.median(axis=1)
    phase = 2 * np.pi * (dates.dayofyear - 1) / np.where(dates.is_leap_year, 366, 365)
    return pd.DataFrame(
        {
            "annual_sin": np.sin(phase),
            "annual_cos": np.cos(phase),
            "weekday": dates.dayofweek,
            "baseline_mw": weeks[7],
            "weekly_median_mw": center,
            "weekly_mad_mw": weeks.sub(center, axis=0).abs().median(axis=1),
            "weeks_observed": weeks.count(axis=1),
        },
        index=dates,
    )


def score(rows):
    actual = rows["actual_mw"]
    low, middle, high = (rows[col] for col in PREDICTIONS)
    return {
        "mae_mw": float((actual - middle).abs().mean()),
        "baseline_mae_mw": float((actual - rows["baseline_mw"]).abs().mean()),
        "pinball_mw": {
            col: float(mean_pinball_loss(actual, rows[col], alpha=q))
            for col, q in zip(PREDICTIONS, QUANTILES, strict=True)
        },
        "mean_width_mw": float((high - low).mean()),
        "coverage": float(actual.between(low, high).mean()),
        "p90_misses": int((actual > high).sum()),
    }


def backtest(hourly):
    daily = daily_targets(hourly).reindex(CALENDAR)
    x = features(daily["actual_mw"], CALENDAR)
    fit = (CALENDAR <= FIT_END) & daily["actual_mw"].notna() & x["baseline_mw"].notna()
    if not fit.any():
        raise ValueError("No complete training dates with an observed D-7 target")

    # Learn deviations from observed weekly median so forecasts can track level changes.
    center = x["weekly_median_mw"]
    residual = daily.loc[fit, "actual_mw"] - center.loc[fit]
    models = [
        GradientBoostingRegressor(
            loss="quantile",
            alpha=q,
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=15,
            random_state=17,
        ).fit(x.loc[fit], residual)
        for q in QUANTILES
    ]

    metrics = {"fit_through": FIT_END.date().isoformat(), "splits": {}}
    outputs = []
    for split, period in (
        ("train", CALENDAR.year <= 2023),
        ("validation", CALENDAR.year == 2024),
        ("test", CALENDAR.year == 2025),
    ):
        embargo = period & (CALENDAR > FIT_END) & (split == "train")
        eligible = period & ~embargo
        incomplete = eligible & daily["actual_mw"].isna()
        missing_week = eligible & daily["actual_mw"].notna() & x["baseline_mw"].isna()
        use = eligible & ~incomplete & ~missing_week
        stats = {
            "calendar_days": int(period.sum()),
            "n": int(use.sum()),
            "exclusions": {
                "fit_embargo": int(embargo.sum()),
                "incomplete_target": int(incomplete.sum()),
                "missing_d_minus_7": int(missing_week.sum()),
            },
        }
        metrics["splits"][split] = stats
        if split == "train":
            continue
        if not use.any():
            raise ValueError(f"No scorable dates in {split}")
        rows = daily.loc[use].copy()
        raw = np.column_stack([model.predict(x.loc[use]) for model in models])
        rows[PREDICTIONS] = np.sort(raw, axis=1) + center.loc[use].to_numpy()[:, None]
        rows["baseline_mw"] = x.loc[use, "baseline_mw"]
        rows["split"] = split
        rows[["start_hour", "end_hour"]] = rows[["start_hour", "end_hour"]].astype(int)
        stats.update(score(rows))
        outputs.append(rows.reset_index()[COLUMNS])

    replay = pd.concat(outputs, ignore_index=True)
    replay["date"] = replay["date"].dt.strftime("%Y-%m-%d")
    return replay, metrics


def main():
    hourly = pd.read_csv(DATA / "hourly.csv", usecols=["date", "hour", "net_mw"])
    replay, metrics = backtest(hourly)
    replay.to_csv(DATA / "backtest.csv", index=False)
    (DATA / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
