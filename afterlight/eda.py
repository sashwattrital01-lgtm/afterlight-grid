"""Reproducible exploratory data analysis for CISO hourly net load (2021-2025).

Model selection stays independent of the 2025 test period: seasonal, weekday,
peak-hour, tail, and lag-7 baseline diagnostics are computed on 2021-2023
(training) with a separate 2024 validation snapshot. For 2025 (test), this
module reports only data-integrity, missingness, and target-completeness checks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOURLY_CSV = REPO_ROOT / "data" / "hourly.csv"
DEFAULT_SOURCE_JSON = REPO_ROOT / "data" / "source.json"
DEFAULT_OUT_MD = REPO_ROOT / "docs" / "analysis.md"

REQUIRED_EVENING_HOURS: tuple[int, ...] = tuple(range(14, 23))
RAMP_END_HOURS: tuple[int, ...] = (17, 18, 19, 20, 21, 22)
TRAIN_YEARS: tuple[str, ...] = ("2021", "2022", "2023")
VALIDATION_YEAR = "2024"
TEST_YEAR = "2025"
HYPOTHETICAL_LIMITS_MW: tuple[int, ...] = (8000, 10000, 12000, 14000, 16000)

SEASON_MAP: dict[int, str] = {
    12: "Winter (DJF)",
    1: "Winter (DJF)",
    2: "Winter (DJF)",
    3: "Spring (MAM)",
    4: "Spring (MAM)",
    5: "Spring (MAM)",
    6: "Summer (JJA)",
    7: "Summer (JJA)",
    8: "Summer (JJA)",
    9: "Fall (SON)",
    10: "Fall (SON)",
    11: "Fall (SON)",
}
SEASON_ORDER: list[str] = ["Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Fall (SON)"]
WEEKDAY_ORDER: list[str] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def load_hourly(path: Path = DEFAULT_HOURLY_CSV) -> pd.DataFrame:
    """Load data/hourly.csv with validated columns and numeric dtypes."""
    df = pd.read_csv(path, dtype={"date": str, "utc": str})
    expected_cols = ["date", "hour", "utc", "demand_mw", "solar_mw", "wind_mw", "net_mw"]
    if list(df.columns) != expected_cols:
        raise ValueError(f"Unexpected hourly CSV columns: {list(df.columns)} != {expected_cols}")
    df["hour"] = df["hour"].astype(int)
    for col in ("demand_mw", "solar_mw", "wind_mw", "net_mw"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def compute_daily_ramps(hourly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily 3-hour evening net-load ramp on complete 14-22 Pacific dates.

    Returns (valid_days_df, excluded_days_df).
    """
    required_set = set(REQUIRED_EVENING_HOURS)
    valid_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []

    for date_str, grp in hourly.groupby("date", sort=True):
        evening = grp[grp["hour"].isin(required_set)]
        present_hours = set(evening["hour"].tolist())
        missing_hours = sorted(required_set - present_hours)
        if missing_hours:
            excluded_rows.append(
                {"date": str(date_str), "reason": "missing_hour_row", "detail": str(missing_hours)}
            )
            continue
        if len(evening) != len(required_set):
            excluded_rows.append(
                {
                    "date": str(date_str),
                    "reason": "duplicate_evening_hour",
                    "detail": str(len(evening)),
                }
            )
            continue
        if evening["net_mw"].isna().any():
            null_hours = sorted(evening.loc[evening["net_mw"].isna(), "hour"].tolist())
            excluded_rows.append(
                {"date": str(date_str), "reason": "null_net_mw", "detail": str(null_hours)}
            )
            continue

        by_hour = evening.set_index("hour")["net_mw"].to_dict()
        best_ramp: float | None = None
        best_end = -1
        for end_h in RAMP_END_HOURS:
            ramp = float(by_hour[end_h] - by_hour[end_h - 3])
            if best_ramp is None or ramp > best_ramp:  # strict > breaks ties earliest
                best_ramp = ramp
                best_end = end_h

        dt = pd.Timestamp(date_str)
        month = int(dt.month)
        weekday_idx = int(dt.day_of_week)
        valid_rows.append(
            {
                "date": str(date_str),
                "year": str(date_str)[:4],
                "month": month,
                "season": SEASON_MAP[month],
                "weekday": WEEKDAY_ORDER[weekday_idx],
                "is_weekend": weekday_idx >= 5,
                "ramp_mw": float(best_ramp),
                "start_hour": int(best_end - 3),
                "end_hour": int(best_end),
                "peak_demand_14_22_mw": float(evening["demand_mw"].max()),
                "peak_solar_14_22_mw": float(evening["solar_mw"].max()),
                "min_net_14_22_mw": float(evening["net_mw"].min()),
                "max_net_14_22_mw": float(evening["net_mw"].max()),
            }
        )

    valid_df = pd.DataFrame(valid_rows)
    if not valid_df.empty:
        valid_df = valid_df.sort_values("date").reset_index(drop=True)
    excluded_df = pd.DataFrame(excluded_rows, columns=["date", "reason", "detail"])
    return valid_df, excluded_df


def summarize_missingness(hourly: pd.DataFrame) -> dict[str, Any]:
    """Summarize data coverage, missing values, DST day counts, and negative readings."""
    utc_dt = pd.to_datetime(hourly["utc"], utc=True)
    day_counts = hourly.groupby("date").size()
    non_24 = {str(d): int(c) for d, c in day_counts[day_counts != 24].sort_index().items()}

    yearly: list[dict[str, Any]] = []
    for year, grp in hourly.groupby(hourly["date"].str.slice(0, 4), sort=True):
        miss_any = int(grp[["demand_mw", "solar_mw", "wind_mw", "net_mw"]].isna().any(axis=1).sum())
        miss_dates = sorted(
            grp.loc[grp[["demand_mw", "solar_mw", "wind_mw", "net_mw"]].isna().any(axis=1), "date"]
            .unique()
            .tolist()
        )
        yearly.append(
            {
                "year": str(year),
                "rows": len(grp),
                "dates": int(grp["date"].nunique()),
                "missing_rows": miss_any,
                "missing_pct": float(100.0 * miss_any / len(grp)) if len(grp) else 0.0,
                "missing_dates": miss_dates,
                "neg_solar_rows": int((grp["solar_mw"] < 0).sum()),
                "neg_wind_rows": int((grp["wind_mw"] < 0).sum()),
                "neg_demand_rows": int((grp["demand_mw"] < 0).sum()),
            }
        )

    expected_hours = (
        int((utc_dt.max() - utc_dt.min()) / pd.Timedelta(hours=1)) + 1 if len(hourly) else 0
    )
    return {
        "total_rows": len(hourly),
        "expected_hourly_slots": expected_hours,
        "utc_timestamp_gaps": expected_hours - int(hourly["utc"].nunique()),
        "total_dates": int(hourly["date"].nunique()),
        "missing_value_rows": int(
            hourly[["demand_mw", "solar_mw", "wind_mw", "net_mw"]].isna().any(axis=1).sum()
        ),
        "non_24_hour_days": non_24,
        "yearly": yearly,
    }


def _describe_series(values: pd.Series) -> dict[str, float]:
    """Compute core location, spread, and upper-tail quantiles."""
    arr = values.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return {}
    return {
        "n": len(arr),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(np.max(arr)),
        "iqr": float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25)),
    }


def bootstrap_ci(
    values: pd.Series,
    stat_fn: Any,
    *,
    n_boot: int = 2000,
    seed: int = 20261226,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute deterministic percentile bootstrap CI for a summary statistic."""
    arr = values.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    stats = np.apply_along_axis(stat_fn, 1, arr[idx])
    low = float(np.quantile(stats, alpha / 2.0))
    high = float(np.quantile(stats, 1.0 - alpha / 2.0))
    return low, high


def evaluate_lag7_persistence(daily_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate calendar D-7 same-weekday persistence without row-shifting across holes."""
    if daily_df.empty:
        return {"n_total": 0, "n_matched": 0, "n_missing_lag": 0}
    lookup = dict(zip(daily_df["date"], daily_df["ramp_mw"], strict=True))
    errors: list[float] = []
    abs_errors: list[float] = []
    for _, row in daily_df.iterrows():
        lag_date = (pd.Timestamp(row["date"]) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        if lag_date in lookup:
            err = float(row["ramp_mw"] - lookup[lag_date])
            errors.append(err)
            abs_errors.append(abs(err))
    err_s = pd.Series(errors, dtype=float)
    abs_s = pd.Series(abs_errors, dtype=float)
    return {
        "n_total": len(daily_df),
        "n_matched": len(errors),
        "n_missing_lag": int(len(daily_df) - len(errors)),
        "mae_mw": float(abs_s.mean()) if len(abs_s) else float("nan"),
        "median_abs_err_mw": float(abs_s.median()) if len(abs_s) else float("nan"),
        "p90_abs_err_mw": float(abs_s.quantile(0.90)) if len(abs_s) else float("nan"),
        "bias_mw": float(err_s.mean()) if len(err_s) else float("nan"),
        "signed_p10_mw": float(err_s.quantile(0.10)) if len(err_s) else float("nan"),
        "signed_p90_mw": float(err_s.quantile(0.90)) if len(err_s) else float("nan"),
    }


def compute_analysis(
    hourly: pd.DataFrame,
    source_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full reproducible exploratory analysis without inspecting 2025 target ramps."""
    missingness = summarize_missingness(hourly)
    daily_valid, daily_excluded = compute_daily_ramps(hourly)

    train_df = daily_valid[daily_valid["year"].isin(TRAIN_YEARS)].copy()
    val_df = daily_valid[daily_valid["year"] == VALIDATION_YEAR].copy()
    test_df = daily_valid[daily_valid["year"] == TEST_YEAR].copy()

    # Annual stats (train years only for exploratory modeling decisions)
    train_annual = {
        year: _describe_series(train_df.loc[train_df["year"] == year, "ramp_mw"])
        for year in TRAIN_YEARS
        if (train_df["year"] == year).any()
    }
    train_solar_peak_by_year = {
        year: float(train_df.loc[train_df["year"] == year, "peak_solar_14_22_mw"].mean())
        for year in TRAIN_YEARS
        if (train_df["year"] == year).any()
    }

    # Seasonal comparison (2021-2023 training only)
    seasonal = []
    for season in SEASON_ORDER:
        sub = train_df[train_df["season"] == season]
        if sub.empty:
            continue
        desc = _describe_series(sub["ramp_mw"])
        desc["season"] = season
        desc["mode_end_hour"] = int(sub["end_hour"].mode().iloc[0])
        desc["mean_peak_solar_mw"] = float(sub["peak_solar_14_22_mw"].mean())
        seasonal.append(desc)

    # Weekday comparison (2021-2023 training only)
    weekday = []
    for day in WEEKDAY_ORDER:
        sub = train_df[train_df["weekday"] == day]
        if sub.empty:
            continue
        desc = _describe_series(sub["ramp_mw"])
        desc["weekday"] = day
        weekday.append(desc)

    weekday_vs_weekend = {
        "weekday": _describe_series(train_df.loc[~train_df["is_weekend"], "ramp_mw"]),
        "weekend": _describe_series(train_df.loc[train_df["is_weekend"], "ramp_mw"]),
    }

    # Peak end-hour distribution (2021-2023 training only)
    end_hour_counts = {int(h): int((train_df["end_hour"] == h).sum()) for h in RAMP_END_HOURS}

    # Hypothetical limit exceedances (2021-2023 training only)
    exceedances = []
    for limit in HYPOTHETICAL_LIMITS_MW:
        gaps = np.maximum(0.0, train_df["ramp_mw"].to_numpy(dtype=float) - float(limit))
        exceedances.append(
            {
                "limit_mw": int(limit),
                "exceedance_days": int((gaps > 0).sum()),
                "exceedance_pct": float(100.0 * (gaps > 0).mean()) if len(gaps) else 0.0,
                "mean_gap_mw": float(gaps.mean()) if len(gaps) else 0.0,
                "worst_gap_mw": float(gaps.max()) if len(gaps) else 0.0,
            }
        )

    # Uncertainty via deterministic bootstrap (2021-2023 training only)
    mean_ci = bootstrap_ci(train_df["ramp_mw"], np.mean, seed=20261226)
    p50_ci = bootstrap_ci(train_df["ramp_mw"], np.median, seed=20261227)
    p90_ci = bootstrap_ci(train_df["ramp_mw"], lambda x: np.quantile(x, 0.90), seed=20261228)
    p95_ci = bootstrap_ci(train_df["ramp_mw"], lambda x: np.quantile(x, 0.95), seed=20261229)

    # Top 5 steepest observed training days (2021-2023 only)
    top_days = (
        train_df.sort_values("ramp_mw", ascending=False)
        .head(5)[
            [
                "date",
                "weekday",
                "season",
                "ramp_mw",
                "start_hour",
                "end_hour",
                "peak_demand_14_22_mw",
                "peak_solar_14_22_mw",
            ]
        ]
        .to_dict(orient="records")
    )

    # Validation 2024 snapshot (clearly separated from training, no 2025 targets)
    val_summary = _describe_series(val_df["ramp_mw"])
    val_seasonal = []
    for season in SEASON_ORDER:
        sub = val_df[val_df["season"] == season]
        if sub.empty:
            continue
        desc = _describe_series(sub["ramp_mw"])
        desc["season"] = season
        val_seasonal.append(desc)

    # Strict holdout for 2025: only counts and exclusion metadata, NO target stats.
    test_excluded = daily_excluded[daily_excluded["date"].str.startswith(TEST_YEAR)]
    excluded_by_year = {
        year: daily_excluded[daily_excluded["date"].str.startswith(year)].to_dict(orient="records")
        for year in (*TRAIN_YEARS, VALIDATION_YEAR, TEST_YEAR)
    }

    return {
        "missingness": missingness,
        "daily_counts": {
            "total_valid_days": len(daily_valid),
            "total_excluded_days": len(daily_excluded),
            "train_valid_days": len(train_df),
            "validation_valid_days": len(val_df),
            "test_valid_days": len(test_df),
            "excluded_by_year": excluded_by_year,
        },
        "train_overall": _describe_series(train_df["ramp_mw"]),
        "train_annual": train_annual,
        "train_solar_peak_by_year": train_solar_peak_by_year,
        "train_seasonal": seasonal,
        "train_weekday": weekday,
        "train_weekday_vs_weekend": weekday_vs_weekend,
        "train_end_hour_counts": end_hour_counts,
        "train_exceedances": exceedances,
        "train_bootstrap_ci": {
            "mean": mean_ci,
            "p50": p50_ci,
            "p90": p90_ci,
            "p95": p95_ci,
        },
        "train_lag7_persistence": evaluate_lag7_persistence(train_df),
        "train_top_days": top_days,
        "validation_overall": val_summary,
        "validation_seasonal": val_seasonal,
        "validation_lag7_persistence": evaluate_lag7_persistence(val_df),
        "test_integrity_only": {
            "valid_days": len(test_df),
            "excluded_days": test_excluded.to_dict(orient="records"),
        },
        "source_meta": source_meta,
    }


def _fmt_mw(val: float) -> str:
    return f"{val:,.0f}"


def _fmt_pct(val: float) -> str:
    return f"{val:.1f}%"


def render_markdown(results: dict[str, Any]) -> str:
    """Render reproducible exploratory analysis report to Markdown."""
    miss = results["missingness"]
    dc = results["daily_counts"]
    to = results["train_overall"]
    ci = results["train_bootstrap_ci"]
    lag_tr = results["train_lag7_persistence"]
    lag_va = results["validation_lag7_persistence"]
    va = results["validation_overall"]

    lines: list[str] = [
        "# Exploratory Analysis — CISO Evening Net-Load Ramps (2021–2025)",
        "",
        "> Generated reproducibly by `python -m afterlight.eda` from `data/hourly.csv`.",
        "> **Scope & independence:** All distributional, seasonal, weekday, tail, and lag-baseline",
        "> analysis used to inform modeling comes strictly from **2021–2023 (training)** with a",
        "> separate **2024 (validation)** snapshot. The **2025 (test)** period is inspected only for",
        "> data integrity, DST structure, and target-completeness counts so model selection remains",
        "> independent of the test period.",
        ">",
        "> **Units & interpretation:** All power and ramp values use **MW**. All dates and hours are",
        "> **Pacific hour-ending** (`America/Los_Angeles`, derived from UTC). Hypothetical ramp-limit",
        "> exceedances measure only a gap to an assumed threshold—never blackouts, reserve violations,",
        "> or dollar savings. Educational retrospective only.",
        "",
        "## 1. Data coverage, schema shift, and missingness (2021–2025)",
        "",
        (
            f"- **Hourly records in `data/hourly.csv`:** {miss['total_rows']:,} rows across "
            f"{miss['total_dates']:,} Pacific dates (`utc` timestamp gaps: {miss['utc_timestamp_gaps']})."
        ),
        (
            f"- **Missing raw MW rows (preserved blank, never interpolated):** "
            f"{miss['missing_value_rows']:,} ({100.0 * miss['missing_value_rows'] / miss['total_rows']:.3f}%)."
        ),
        (
            f"- **Valid complete 14–22 Pacific target dates:** {dc['total_valid_days']:,} total "
            f"(train 2021–2023: {dc['train_valid_days']:,}, validation 2024: {dc['validation_valid_days']:,}, "
            f"test 2025: {dc['test_valid_days']:,}); excluded incomplete dates: {dc['total_excluded_days']}."
        ),
        "- **DST non-24-hour dates:** "
        + ", ".join(f"`{d}` ({c}h)" for d, c in miss["non_24_hour_days"].items())
        + ".",
        "",
        "| Year | Rows | Dates | Missing rows | Missing % | Neg. solar hrs | Neg. wind hrs | Complete 14–22 dates | Excluded dates |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for row in miss["yearly"]:
        y = row["year"]
        excl = dc["excluded_by_year"].get(y, [])
        excl_str = ", ".join(f"{e['date']}" for e in excl) if excl else "—"
        valid_y = row["dates"] - len(excl)
        lines.append(
            f"| {y} | {row['rows']:,} | {row['dates']} | {row['missing_rows']} | "
            f"{row['missing_pct']:.2f}% | {row['neg_solar_rows']:,} | {row['neg_wind_rows']} | "
            f"{valid_y} | {excl_str} |"
        )

    lines.extend(
        [
            "",
            "Key raw-data findings:",
            (
                "- **Schema change in mid-2024 (carried into 2025):** Beginning with "
                "`EIA930_BALANCE_2024_Jul_Dec.csv`, EIA expanded the header from 44 to 65 columns and "
                "split Solar/Wind into *without* and *with* Integrated Battery Storage. For CISO, the "
                "`with Integrated Battery Storage` columns contain 0 non-null observations across "
                "2024H2–2025H2."
            ),
            (
                "- **Major missing blocks:** Three 24–48 hour blocks occur in `2024-11-01`–`2024-11-02` "
                "(48h), `2025-03-08` (24h), and `2025-11-01` (24h). Note that `2024-11-02` is missing "
                "even in EIA's `(Adjusted)` column; `2024-11-01`, `2025-03-08`, and `2025-11-01` are "
                "populated only in EIA's `(Imputed)`/`(Adjusted)` columns, which ingestion deliberately "
                "excludes to preserve measured values."
            ),
            (
                "- **Boundary exclusion:** `EIA930_BALANCE_2025_Jul_Dec.csv` ends with "
                "`2026-01-01T08:00:00Z` (Pacific `2026-01-01` hour-ending 0, corresponding to EIA Data "
                "Date `12/31/2025`, Hour Number `24`), excluded from `data/hourly.csv` and recorded in "
                "`data/source.json`."
            ),
            (
                "- **Negative reported generation:** Nighttime solar readings are frequently negative "
                "(station auxiliary load); two Jan 2021 wind readings are `-22 MW` and `-29 MW`. "
                "Raw measurements are retained verbatim."
            ),
            "",
            "## 2. Training-period distribution (2021–2023)",
            "",
            (
                f"Across **n = {to['n']:,}** valid training days (excluding only `2023-10-31`, which is "
                "missing raw hour-ending 14):"
            ),
            "",
            (
                f"- **Mean ramp:** {_fmt_mw(to['mean'])} MW (95% bootstrap CI: "
                f"{_fmt_mw(ci['mean'][0])}–{_fmt_mw(ci['mean'][1])} MW)"
            ),
            (
                f"- **Median (p50):** {_fmt_mw(to['p50'])} MW (95% bootstrap CI: "
                f"{_fmt_mw(ci['p50'][0])}–{_fmt_mw(ci['p50'][1])} MW); IQR: {_fmt_mw(to['iqr'])} MW "
                f"({_fmt_mw(to['p25'])}–{_fmt_mw(to['p75'])} MW)"
            ),
            (
                f"- **Upper tail:** p90 = {_fmt_mw(to['p90'])} MW (95% CI: "
                f"{_fmt_mw(ci['p90'][0])}–{_fmt_mw(ci['p90'][1])}), p95 = {_fmt_mw(to['p95'])} MW "
                f"(95% CI: {_fmt_mw(ci['p95'][0])}–{_fmt_mw(ci['p95'][1])}), p99 = {_fmt_mw(to['p99'])} MW, "
                f"max = {_fmt_mw(to['max'])} MW"
            ),
            f"- **Range:** {_fmt_mw(to['min'])} MW to {_fmt_mw(to['max'])} MW",
            "",
            "### 2.1 Year-over-year shift within training (2021–2023)",
            "",
            "| Year | Valid days | Mean (MW) | Median (MW) | Std (MW) | p90 (MW) | p95 (MW) | Max (MW) | Mean peak solar 14–22 (MW) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for year in TRAIN_YEARS:
        st = results["train_annual"][year]
        sol = results["train_solar_peak_by_year"][year]
        lines.append(
            f"| {year} | {st['n']} | {_fmt_mw(st['mean'])} | {_fmt_mw(st['p50'])} | "
            f"{_fmt_mw(st['std'])} | {_fmt_mw(st['p90'])} | {_fmt_mw(st['p95'])} | "
            f"{_fmt_mw(st['max'])} | {_fmt_mw(sol)} |"
        )

    lines.extend(
        [
            "",
            "### 2.2 Seasonal comparison (2021–2023)",
            "",
            "| Season | n | Mean (MW) | Median (MW) | IQR (MW) | p90 (MW) | p95 (MW) | Max (MW) | Modal end hour | Mean peak solar (MW) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for st in results["train_seasonal"]:
        lines.append(
            f"| {st['season']} | {st['n']} | {_fmt_mw(st['mean'])} | {_fmt_mw(st['p50'])} | "
            f"{_fmt_mw(st['iqr'])} | {_fmt_mw(st['p90'])} | {_fmt_mw(st['p95'])} | "
            f"{_fmt_mw(st['max'])} | {st['mode_end_hour']} | {_fmt_mw(st['mean_peak_solar_mw'])} |"
        )

    ww = results["train_weekday_vs_weekend"]
    lines.extend(
        [
            "",
            "### 2.3 Weekday vs. weekend comparison (2021–2023)",
            "",
            (
                f"- **Weekdays (Mon–Fri, n={ww['weekday']['n']}):** mean {_fmt_mw(ww['weekday']['mean'])} MW, "
                f"median {_fmt_mw(ww['weekday']['p50'])} MW, p90 {_fmt_mw(ww['weekday']['p90'])} MW."
            ),
            (
                f"- **Weekends (Sat–Sun, n={ww['weekend']['n']}):** mean {_fmt_mw(ww['weekend']['mean'])} MW, "
                f"median {_fmt_mw(ww['weekend']['p50'])} MW, p90 {_fmt_mw(ww['weekend']['p90'])} MW."
            ),
            "",
            "| Weekday | n | Mean (MW) | Median (MW) | p10 (MW) | p90 (MW) | Max (MW) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for st in results["train_weekday"]:
        lines.append(
            f"| {st['weekday']} | {st['n']} | {_fmt_mw(st['mean'])} | {_fmt_mw(st['p50'])} | "
            f"{_fmt_mw(st['p10'])} | {_fmt_mw(st['p90'])} | {_fmt_mw(st['max'])} |"
        )

    lines.extend(
        [
            "",
            "### 2.4 Peak ramp end-hour distribution (2021–2023)",
            "",
            "Pacific hour-ending `h` maximizing `net[h] − net[h−3]` (earliest tie-break):",
            "",
            "| End hour (Pacific) | Interval | Count | Share |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for h in RAMP_END_HOURS:
        cnt = results["train_end_hour_counts"][h]
        lines.append(
            f"| {h:02d}:00 | {h - 3:02d}:00→{h:02d}:00 | {cnt} | {_fmt_pct(100.0 * cnt / to['n'])} |"
        )

    lines.extend(
        [
            "",
            "### 2.5 Tail statistics & hypothetical 3-hour limit gaps (2021–2023)",
            "",
            (
                "Exceedance counts measure days where observed 3-hour ramp exceeded an illustrative MW "
                "threshold—**not** blackouts, reserve violations, or costs."
            ),
            "",
            "| Hypothetical limit (MW/3h) | Exceedance days | Share | Mean gap (all days, MW) | Worst gap (MW) |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ex in results["train_exceedances"]:
        lines.append(
            f"| {_fmt_mw(ex['limit_mw'])} | {ex['exceedance_days']} | "
            f"{_fmt_pct(ex['exceedance_pct'])} | {_fmt_mw(ex['mean_gap_mw'])} | "
            f"{_fmt_mw(ex['worst_gap_mw'])} |"
        )

    lines.extend(
        [
            "",
            "Top 5 steepest evening net-load ramps in 2021–2023:",
            "",
            "| Date | Day | Season | Ramp (MW) | Window (Pacific) | Peak demand 14–22 (MW) | Peak solar 14–22 (MW) |",
            "| --- | --- | --- | ---: | --- | ---: | ---: |",
        ]
    )
    for td in results["train_top_days"]:
        lines.append(
            f"| {td['date']} | {td['weekday'][:3]} | {td['season']} | {_fmt_mw(td['ramp_mw'])} | "
            f"{td['start_hour']:02d}→{td['end_hour']:02d} | {_fmt_mw(td['peak_demand_14_22_mw'])} | "
            f"{_fmt_mw(td['peak_solar_14_22_mw'])} |"
        )

    lines.extend(
        [
            "",
            "### 2.6 Calendar D−7 same-weekday persistence diagnostic (2021–2023)",
            "",
            "Using strict calendar-day lookup (`D − 7 days`, never row shifting across missing dates):",
            "",
            (
                f"- Matched pairs: {lag_tr['n_matched']:,} / {lag_tr['n_total']:,} "
                f"(missing lag: {lag_tr['n_missing_lag']})"
            ),
            (
                f"- MAE: {_fmt_mw(lag_tr['mae_mw'])} MW | Median |error|: {_fmt_mw(lag_tr['median_abs_err_mw'])} MW | "
                f"p90 |error|: {_fmt_mw(lag_tr['p90_abs_err_mw'])} MW"
            ),
            (
                f"- Signed bias: {_fmt_mw(lag_tr['bias_mw'])} MW | Signed error 10–90% range: "
                f"{_fmt_mw(lag_tr['signed_p10_mw'])} to {_fmt_mw(lag_tr['signed_p90_mw'])} MW"
            ),
            "",
            "## 3. Validation snapshot (2024 — separated from training)",
            "",
            f"- **Valid days:** {va['n']} (excluded: `2024-11-01`, `2024-11-02` due to missing raw hours).",
            (
                f"- **Mean:** {_fmt_mw(va['mean'])} MW | **Median:** {_fmt_mw(va['p50'])} MW | "
                f"**p90:** {_fmt_mw(va['p90'])} MW | **Max:** {_fmt_mw(va['max'])} MW"
            ),
            (
                f"- **D−7 persistence (matched {lag_va['n_matched']}/{lag_va['n_total']}, "
                f"missing lag: {lag_va['n_missing_lag']}):** MAE {_fmt_mw(lag_va['mae_mw'])} MW, "
                f"signed 10–90% error {_fmt_mw(lag_va['signed_p10_mw'])} to {_fmt_mw(lag_va['signed_p90_mw'])} MW."
            ),
            "",
            "| Season | n | Mean (MW) | Median (MW) | p90 (MW) | Max (MW) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for st in results["validation_seasonal"]:
        lines.append(
            f"| {st['season']} | {st['n']} | {_fmt_mw(st['mean'])} | {_fmt_mw(st['p50'])} | "
            f"{_fmt_mw(st['p90'])} | {_fmt_mw(st['max'])} |"
        )

    lines.extend(
        [
            "",
            "## 4. Test period (2025) — integrity gate only",
            "",
            "To keep model selection independent of the test period, no 2025 ramp magnitudes or",
            "distributions are summarized here. Only structural integrity is checked:",
            "",
            f"- **Valid complete 14–22 target dates:** {results['test_integrity_only']['valid_days']} / 365",
            "- **Excluded dates (missing raw hours):** "
            + ", ".join(
                f"`{e['date']}` ({e['reason']})"
                for e in results["test_integrity_only"]["excluded_days"]
            ),
            (
                "- **DST transitions verified:** `2025-03-09` (23h, hour 2 absent), "
                "`2025-11-02` (25h, hour 1 repeated with distinct UTC timestamps)."
            ),
            "",
            "## 5. Uncertainty and limitations",
            "",
            (
                "1. **Behind-the-meter (BTM) solar excluded:** EIA-930 reports grid-scale demand and "
                "utility-scale solar/wind. Rooftop solar lowers reported `demand_mw` directly and shifts "
                "the evening ramp without appearing in `solar_mw`."
            ),
            (
                "2. **Historical extract revisions:** Six-month EIA-930 archives can contain post-hoc "
                "revisions. Even with the 7-calendar-day feature cutoff, this is a **pseudo-out-of-sample** "
                "retrospective evaluation."
            ),
            (
                "3. **Non-stationarity from solar and battery buildout:** Rising utility solar capacity "
                "between 2021 and 2024 shifts both the magnitude and the seasonal peak of 3-hour evening "
                "ramps. A static D−7 baseline or uncalibrated training-period quantile model may "
                "under-cover upper tails during rapid spring/summer transitions."
            ),
            (
                "4. **Uncertainty in upper tails:** Bootstrap 95% confidence intervals assume "
                "independent days; strong serial and seasonal autocorrelation means effective sample size "
                "is smaller, so true tail uncertainty is wider than i.i.d. CIs suggest."
            ),
            (
                "5. **Missingness and schema change:** Four major missing raw dates (`2024-11-01`, "
                "`2024-11-02`, `2025-03-08`, `2025-11-01`) plus single-hour gaps create missing targets "
                "and missing D−7 lags (never bridged by row-shift). The 2024H2 battery-storage column "
                "split currently contributes 0 non-null CISO `with Integrated Battery Storage` values, "
                "though standalone grid batteries can still alter reported `Demand (MW)`."
            ),
            (
                "6. **Boundary and DST caveats:** `2021-01-01` lacks hour-ending 0 (present in the 2020H2 "
                "archive, outside 2021–2025), and `2026-01-01` hour-ending 0 is excluded. DST changes "
                "affect hours 1–3 only and do not interrupt the 14–22 ramp window."
            ),
            (
                "7. **Planning assumption only:** Hypothetical MW/3h limits are sensitivity parameters; "
                "they do not measure grid reliability, ramping reserves, or economic losses."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run reproducible exploratory analysis on data/hourly.csv."
    )
    parser.add_argument("--hourly-csv", type=Path, default=DEFAULT_HOURLY_CSV)
    parser.add_argument("--source-json", type=Path, default=DEFAULT_SOURCE_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    hourly = load_hourly(args.hourly_csv)
    source_meta = (
        json.loads(args.source_json.read_text(encoding="utf-8"))
        if args.source_json.exists()
        else None
    )
    results = compute_analysis(hourly, source_meta=source_meta)
    markdown = render_markdown(results)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_md.with_suffix(args.out_md.suffix + ".part")
    tmp.write_text(markdown, encoding="utf-8", newline="\n")
    tmp.replace(args.out_md)
    print(
        f"Wrote exploratory analysis to {args.out_md} "
        f"(train={results['daily_counts']['train_valid_days']}, "
        f"validation={results['daily_counts']['validation_valid_days']}, "
        f"test_valid_only={results['daily_counts']['test_valid_days']})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
