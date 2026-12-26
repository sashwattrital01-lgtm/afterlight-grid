"""Fetch, validate, cache, and normalize EIA-930 BALANCE data for CISO."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_OUT_CSV = REPO_ROOT / "data" / "hourly.csv"
DEFAULT_OUT_JSON = REPO_ROOT / "data" / "source.json"

BASE_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles"
YEARS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025)
HALVES: tuple[str, ...] = ("Jan_Jun", "Jul_Dec")
BA_CODE = "CISO"
PACIFIC_TZ = "America/Los_Angeles"
MIN_PACIFIC_DATE = "2021-01-01"
MAX_PACIFIC_DATE = "2025-12-31"
OUTPUT_COLUMNS: list[str] = [
    "date",
    "hour",
    "utc",
    "demand_mw",
    "solar_mw",
    "wind_mw",
    "net_mw",
]

LEGACY_DEMAND_COL = "Demand (MW)"
LEGACY_SOLAR_COLS = ("Net Generation (MW) from Solar",)
LEGACY_WIND_COLS = ("Net Generation (MW) from Wind",)

SPLIT_SOLAR_COLS = (
    "Net Generation (MW) from Solar without Integrated Battery Storage",
    "Net Generation (MW) from Solar with Integrated Battery Storage",
)
SPLIT_WIND_COLS = (
    "Net Generation (MW) from Wind without Integrated Battery Storage",
    "Net Generation (MW) from Wind with Integrated Battery Storage",
)

IDENTITY_COLS = ("Balancing Authority", "UTC Time at End of Hour", LEGACY_DEMAND_COL)
EIA_DT_FORMAT = "%m/%d/%Y %I:%M:%S %p"
USER_AGENT = "afterlight-grid-ingest/1.0 (https://www.eia.gov/electricity/930-content/about.html)"


def expected_files(
    years: tuple[int, ...] = YEARS,
    halves: tuple[str, ...] = HALVES,
    base_url: str = BASE_URL,
) -> list[dict[str, Any]]:
    """Return metadata entries for the EIA-930 six-month BALANCE CSVs."""
    entries: list[dict[str, Any]] = []
    for year in years:
        for half in halves:
            filename = f"EIA930_BALANCE_{year}_{half}.csv"
            entries.append(
                {
                    "filename": filename,
                    "url": f"{base_url.rstrip('/')}/{filename}",
                    "year": year,
                    "half": half,
                }
            )
    return entries


def sha256_file(path: Path) -> str:
    """Compute streamed SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_schema(columns: list[str]) -> dict[str, Any]:
    """Identify the EIA-930 fuel column schema for a BALANCE CSV header."""
    col_set = set(columns)
    missing_id = [col for col in IDENTITY_COLS if col not in col_set]
    if missing_id:
        raise ValueError(f"Missing required identity columns: {missing_id}")

    if all(col in col_set for col in SPLIT_SOLAR_COLS + SPLIT_WIND_COLS):
        return {
            "schema_name": "battery_split_2024h2_2025",
            "demand_col": LEGACY_DEMAND_COL,
            "solar_cols": list(SPLIT_SOLAR_COLS),
            "wind_cols": list(SPLIT_WIND_COLS),
            "column_count": len(columns),
        }

    if all(col in col_set for col in LEGACY_SOLAR_COLS + LEGACY_WIND_COLS):
        return {
            "schema_name": "legacy_2021_2024h1",
            "demand_col": LEGACY_DEMAND_COL,
            "solar_cols": list(LEGACY_SOLAR_COLS),
            "wind_cols": list(LEGACY_WIND_COLS),
            "column_count": len(columns),
        }

    raise ValueError(
        "Unrecognized EIA-930 BALANCE schema: neither legacy Solar/Wind nor "
        "battery-split Solar/Wind columns are present."
    )


def validate_raw_csv(path: Path) -> tuple[list[str], dict[str, Any]]:
    """Validate that a cached CSV exists, is non-empty, and has a known header."""
    if not path.exists():
        raise FileNotFoundError(f"Raw CSV does not exist: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Raw CSV is empty: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
    if not header:
        raise ValueError(f"Raw CSV has no header row: {path}")
    schema = detect_schema(header)
    return header, schema


def download_file(
    url: str,
    dest: Path,
    *,
    retries: int = 3,
    backoff_seconds: float = 2.0,
    timeout: int = 120,
) -> Path:
    """Download a CSV atomically with retry and schema validation."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise urllib.error.HTTPError(url, status, f"HTTP {status}", resp.headers, None)
                with part_path.open("wb") as out_fh:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out_fh.write(chunk)
            validate_raw_csv(part_path)
            part_path.replace(dest)
            return dest
        except (OSError, ValueError, urllib.error.URLError) as exc:
            last_error = exc
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(backoff_seconds * (2 ** (attempt - 1)))

    raise RuntimeError(
        f"Failed to download {url} after {retries} attempts: {last_error}"
    ) from last_error


def ensure_raw_files(
    raw_dir: Path,
    file_entries: list[dict[str, Any]],
    *,
    offline: bool = False,
    refresh: bool = False,
    retries: int = 3,
    backoff_seconds: float = 2.0,
    timeout: int = 120,
) -> list[dict[str, Any]]:
    """Ensure all expected raw CSVs are present and validated in the local cache."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    resolved: list[dict[str, Any]] = []
    for entry in file_entries:
        dest = raw_dir / entry["filename"]
        cache_hit = False
        if dest.exists() and not refresh:
            validate_raw_csv(dest)
            cache_hit = True
        elif offline:
            raise FileNotFoundError(f"Offline mode enabled and cached file missing: {dest}")
        else:
            download_file(
                entry["url"],
                dest,
                retries=retries,
                backoff_seconds=backoff_seconds,
                timeout=timeout,
            )
        resolved.append({**entry, "path": dest, "cache_hit": cache_hit})
    return resolved


def parse_utc_timestamps(series: pd.Series) -> pd.Series:
    """Parse EIA UTC end-of-hour strings into timezone-aware UTC timestamps."""
    parsed = pd.to_datetime(series, format=EIA_DT_FORMAT, utc=True, errors="coerce")
    if parsed.isna().any():
        fallback_mask = parsed.isna() & series.notna() & (series.str.strip() != "")
        if fallback_mask.any():
            fallback = pd.to_datetime(series[fallback_mask], utc=True, errors="coerce")
            parsed.loc[fallback_mask] = fallback
    if parsed.isna().any():
        bad_examples = series[parsed.isna()].head(5).tolist()
        raise ValueError(f"Unparseable UTC timestamps encountered: {bad_examples}")
    return parsed


def _combine_fuel_columns(frame: pd.DataFrame, cols: list[str]) -> tuple[pd.Series, dict[str, int]]:
    """Sum one or more raw fuel generation columns without turning all-missing into zero."""
    non_null_counts: dict[str, int] = {}
    numeric_cols: list[pd.Series] = []
    for col in cols:
        series = pd.to_numeric(frame[col], errors="coerce")
        non_null_counts[col] = int(series.notna().sum())
        numeric_cols.append(series)

    if len(numeric_cols) == 1:
        return numeric_cols[0], non_null_counts

    combined = pd.concat(numeric_cols, axis=1).sum(axis=1, min_count=1)
    return combined, non_null_counts


def _count_raw_vs_adjusted_diffs(frame: pd.DataFrame, raw_col: str) -> dict[str, int]:
    """Compare raw column against EIA's Imputed and Adjusted counterparts when present."""
    adj_col = f"{raw_col} (Adjusted)"
    imp_col = f"{raw_col} (Imputed)"
    stats: dict[str, int] = {}
    raw_num = pd.to_numeric(frame[raw_col], errors="coerce")
    if imp_col in frame.columns:
        imp_num = pd.to_numeric(frame[imp_col], errors="coerce")
        stats["imputed_non_null"] = int(imp_num.notna().sum())
    if adj_col in frame.columns:
        adj_num = pd.to_numeric(frame[adj_col], errors="coerce")
        both = raw_num.notna() & adj_num.notna()
        stats["raw_differs_from_adjusted"] = int((raw_num[both] != adj_num[both]).sum())
        stats["adjusted_missing"] = int(adj_num.isna().sum())
    return stats


def parse_balance_file(
    path: Path,
    *,
    ba_code: str = BA_CODE,
    url: str | None = None,
    cache_hit: bool | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read one EIA-930 BALANCE CSV and extract normalized CISO observations."""
    header, schema = validate_raw_csv(path)
    raw_df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False)
    total_rows = len(raw_df)

    ba_series = raw_df["Balancing Authority"].fillna("").str.strip()
    filtered = raw_df[ba_series == ba_code].copy()
    if filtered.empty:
        raise ValueError(f"No {ba_code} rows found in {path.name}")

    utc_ts = parse_utc_timestamps(filtered["UTC Time at End of Hour"])
    pacific_ts = utc_ts.dt.tz_convert(PACIFIC_TZ)

    demand_mw = pd.to_numeric(filtered[schema["demand_col"]], errors="coerce")
    solar_mw, solar_non_null = _combine_fuel_columns(filtered, schema["solar_cols"])
    wind_mw, wind_non_null = _combine_fuel_columns(filtered, schema["wind_cols"])

    # Any missing component leaves net_mw missing rather than imputing zero.
    net_mw = demand_mw - solar_mw - wind_mw

    # Track any local-time discrepancies against EIA's reported Local Time column.
    local_time_mismatches = 0
    if "Local Time at End of Hour" in filtered.columns:
        eia_local = pd.to_datetime(
            filtered["Local Time at End of Hour"], format=EIA_DT_FORMAT, errors="coerce"
        )
        pac_naive = pacific_ts.dt.tz_localize(None)
        comparable = eia_local.notna()
        local_time_mismatches = int((eia_local[comparable] != pac_naive[comparable]).sum())

    out = pd.DataFrame(
        {
            "date": pacific_ts.dt.strftime("%Y-%m-%d"),
            "hour": pacific_ts.dt.hour.astype(int),
            "utc": utc_ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "demand_mw": demand_mw.astype(float),
            "solar_mw": solar_mw.astype(float),
            "wind_mw": wind_mw.astype(float),
            "net_mw": net_mw.astype(float),
            "_source_file": path.name,
        }
    )

    adj_notes: dict[str, Any] = {
        "demand": _count_raw_vs_adjusted_diffs(filtered, schema["demand_col"]),
        "solar": _count_raw_vs_adjusted_diffs(filtered, schema["solar_cols"][0]),
        "wind": _count_raw_vs_adjusted_diffs(filtered, schema["wind_cols"][0]),
    }

    # Check if the file carries EIA's known adjusted-header typos.
    header_anomalies = [col for col in header if "witho Integrated" in col or "  (Adjusted)" in col]

    meta: dict[str, Any] = {
        "filename": path.name,
        "url": url,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "cache_hit": cache_hit,
        "schema_name": schema["schema_name"],
        "column_count": schema["column_count"],
        "demand_column": schema["demand_col"],
        "solar_columns": schema["solar_cols"],
        "wind_columns": schema["wind_cols"],
        "total_rows": int(total_rows),
        "ciso_rows": len(out),
        "utc_min": str(out["utc"].min()),
        "utc_max": str(out["utc"].max()),
        "missing_demand_rows": int(demand_mw.isna().sum()),
        "missing_solar_rows": int(solar_mw.isna().sum()),
        "missing_wind_rows": int(wind_mw.isna().sum()),
        "missing_net_rows": int(net_mw.isna().sum()),
        "solar_column_non_null": solar_non_null,
        "wind_column_non_null": wind_non_null,
        "local_vs_utc_pacific_mismatches": local_time_mismatches,
        "raw_vs_adjusted": adj_notes,
        "header_anomalies": header_anomalies,
    }
    return out, meta


def _summarize_missing_blocks(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Collapse contiguous missing UTC hours into readable ranges."""
    missing = df[df[["demand_mw", "solar_mw", "wind_mw", "net_mw"]].isna().any(axis=1)].copy()
    if missing.empty:
        return []
    utc_dt = pd.to_datetime(missing["utc"], utc=True)
    missing = missing.assign(_utc_dt=utc_dt).sort_values("_utc_dt").reset_index(drop=True)
    is_new_block = missing["_utc_dt"].diff() != pd.Timedelta(hours=1)
    missing["_block"] = is_new_block.cumsum()

    blocks: list[dict[str, Any]] = []
    for _, grp in missing.groupby("_block", sort=True):
        blocks.append(
            {
                "utc_start": str(grp["utc"].iloc[0]),
                "utc_end": str(grp["utc"].iloc[-1]),
                "hours": len(grp),
                "pacific_dates": sorted(grp["date"].unique().tolist()),
                "missing_demand": int(grp["demand_mw"].isna().sum()),
                "missing_solar": int(grp["solar_mw"].isna().sum()),
                "missing_wind": int(grp["wind_mw"].isna().sum()),
            }
        )
    return blocks


def _summarize_utc_gaps(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Report any missing hourly timestamps between the dataset's min and max UTC."""
    if df.empty:
        return []
    utc_idx = pd.DatetimeIndex(pd.to_datetime(df["utc"], utc=True)).sort_values()
    expected = pd.date_range(utc_idx[0], utc_idx[-1], freq="h", tz="UTC")
    absent = expected.difference(utc_idx)
    if absent.empty:
        return []
    s = pd.Series(absent)
    is_new = s.diff() != pd.Timedelta(hours=1)
    groups = is_new.cumsum()
    gaps: list[dict[str, Any]] = []
    for _, grp in s.groupby(groups):
        gaps.append(
            {
                "utc_start": grp.iloc[0].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "utc_end": grp.iloc[-1].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "hours": len(grp),
            }
        )
    return gaps


def _complete_14_22_by_year(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Count total Pacific dates and dates with complete non-null hours 14..22 per year."""
    required_hours = set(range(14, 23))
    summary: dict[str, dict[str, int]] = {}
    for year, ygrp in df.groupby(df["date"].str.slice(0, 4), sort=True):
        total_dates = int(ygrp["date"].nunique())
        complete_dates = 0
        for _, dgrp in ygrp.groupby("date", sort=True):
            sub = dgrp[dgrp["hour"].isin(required_hours)]
            if set(sub["hour"]) == required_hours and not sub["net_mw"].isna().any():
                complete_dates += 1
        summary[str(year)] = {
            "total_dates": total_dates,
            "complete_14_22_dates": complete_dates,
            "incomplete_14_22_dates": total_dates - complete_dates,
        }
    return summary


def build_hourly_dataset(
    file_entries: list[dict[str, Any]],
    *,
    ba_code: str = BA_CODE,
    min_date: str | None = MIN_PACIFIC_DATE,
    max_date: str | None = MAX_PACIFIC_DATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build normalized CISO hourly dataframe and provenance metadata from raw CSVs."""
    frames: list[pd.DataFrame] = []
    sources: list[dict[str, Any]] = []

    for entry in file_entries:
        path = Path(entry["path"])
        frame, meta = parse_balance_file(
            path,
            ba_code=ba_code,
            url=entry.get("url"),
            cache_hit=entry.get("cache_hit"),
        )
        frames.append(frame)
        sources.append(meta)

    combined = pd.concat(frames, ignore_index=True)
    combined["_utc_dt"] = pd.to_datetime(combined["utc"], utc=True)
    combined = combined.sort_values("_utc_dt").reset_index(drop=True)

    # Check duplicate UTC instants: fail on conflicting values, drop identical duplicates.
    dup_mask = combined.duplicated(subset=["utc"], keep=False)
    duplicate_rows_dropped = 0
    if dup_mask.any():
        dups = combined[dup_mask]
        for utc_val, grp in dups.groupby("utc"):
            vals = grp[["demand_mw", "solar_mw", "wind_mw", "net_mw"]].drop_duplicates()
            if len(vals) > 1:
                raise ValueError(f"Conflicting duplicate rows for UTC instant {utc_val}")
        duplicate_rows_dropped = int(combined.duplicated(subset=["utc"], keep="first").sum())
        combined = combined.drop_duplicates(subset=["utc"], keep="first").reset_index(drop=True)

    exclusions: list[dict[str, Any]] = []
    if duplicate_rows_dropped:
        exclusions.append(
            {
                "reason": "exact_duplicate_utc_across_files",
                "rows": duplicate_rows_dropped,
            }
        )

    # Exclude partial boundary hours outside the target Pacific calendar range (2021-2025).
    if min_date is not None or max_date is not None:
        in_range = pd.Series(True, index=combined.index)
        if min_date is not None:
            in_range &= combined["date"] >= min_date
        if max_date is not None:
            in_range &= combined["date"] <= max_date
        excluded = combined[~in_range]
        if not excluded.empty:
            exclusions.append(
                {
                    "reason": "outside_target_pacific_date_window",
                    "target_window": {"min_date": min_date, "max_date": max_date},
                    "rows": len(excluded),
                    "utc_timestamps": excluded["utc"].tolist(),
                    "pacific_dates": sorted(excluded["date"].unique().tolist()),
                    "note": (
                        "EIA930_BALANCE_2025_Jul_Dec.csv ends at 2026-01-01T08:00:00Z "
                        "(Pacific 2026-01-01 hour-ending 0, corresponding to EIA Data Date "
                        "12/31/2025 Hour Number 24)."
                        if "2026-01-01" in excluded["date"].values
                        else "Filtered outside requested Pacific date window."
                    ),
                }
            )
        combined = combined[in_range].reset_index(drop=True)

    output_df = combined[OUTPUT_COLUMNS].copy()

    # Validate exact arithmetic identity on every non-null row.
    valid_mask = output_df[["demand_mw", "solar_mw", "wind_mw", "net_mw"]].notna().all(axis=1)
    max_arith_err = (
        float(
            (
                output_df.loc[valid_mask, "net_mw"]
                - (
                    output_df.loc[valid_mask, "demand_mw"]
                    - output_df.loc[valid_mask, "solar_mw"]
                    - output_df.loc[valid_mask, "wind_mw"]
                )
            )
            .abs()
            .max()
        )
        if valid_mask.any()
        else 0.0
    )
    if max_arith_err != 0.0:
        raise ValueError(f"Net load identity violation: max abs error = {max_arith_err}")

    day_counts = output_df.groupby("date").size().sort_index()
    non_24_days = {str(d): int(c) for d, c in day_counts[day_counts != 24].items()}

    missing_any = int(
        output_df[["demand_mw", "solar_mw", "wind_mw", "net_mw"]].isna().any(axis=1).sum()
    )
    neg_demand = int((output_df["demand_mw"] < 0).sum())
    neg_solar = int((output_df["solar_mw"] < 0).sum())
    neg_wind = int((output_df["wind_mw"] < 0).sum())

    # Aggregate raw-vs-adjusted stats across all files.
    agg_raw_vs_adj = {
        metric: {
            "imputed_non_null": sum(
                s["raw_vs_adjusted"][metric].get("imputed_non_null", 0) for s in sources
            ),
            "raw_differs_from_adjusted": sum(
                s["raw_vs_adjusted"][metric].get("raw_differs_from_adjusted", 0) for s in sources
            ),
            "adjusted_missing": sum(
                s["raw_vs_adjusted"][metric].get("adjusted_missing", 0) for s in sources
            ),
        }
        for metric in ("demand", "solar", "wind")
    }

    total_ciso_non_null_battery_solar = sum(
        s["solar_column_non_null"].get(SPLIT_SOLAR_COLS[1], 0) for s in sources
    )
    total_ciso_non_null_battery_wind = sum(
        s["wind_column_non_null"].get(SPLIT_WIND_COLS[1], 0) for s in sources
    )

    metadata: dict[str, Any] = {
        "dataset": "EIA-930 Hourly Electric Grid Monitor — BALANCE (CISO)",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "balancing_authority": ba_code,
        "timezone": PACIFIC_TZ,
        "hour_convention": (
            "Pacific hour-ending local instant (0-23) derived from UTC Time at End of Hour "
            "using America/Los_Angeles. Spring-forward days have 23 rows (hour 2 absent); "
            "fall-back days have 25 rows (hour 1 appears twice with distinct UTC timestamps)."
        ),
        "retrospective_notice": (
            "EIA-930 six-month archive CSVs are historical extracts that may include post-hoc "
            "revisions. Use for educational retrospective evaluation only."
        ),
        "output": {
            "csv_path": "data/hourly.csv",
            "columns": OUTPUT_COLUMNS,
            "rows": len(output_df),
            "unique_utc": int(output_df["utc"].nunique()),
            "unique_dates": int(output_df["date"].nunique()),
            "utc_min": str(output_df["utc"].min()),
            "utc_max": str(output_df["utc"].max()),
            "date_min": str(output_df["date"].min()),
            "date_max": str(output_df["date"].max()),
            "non_null_complete_rows": int(valid_mask.sum()),
            "missing_value_rows": missing_any,
        },
        "field_choices": {
            "demand_mw": "Raw reported 'Demand (MW)' (not Imputed or Adjusted).",
            "solar_mw": (
                "Raw reported 'Net Generation (MW) from Solar' for 2021_Jan_Jun through "
                "2024_Jan_Jun; sum of 'Net Generation (MW) from Solar without Integrated Battery "
                "Storage' and 'Net Generation (MW) from Solar with Integrated Battery Storage' "
                "(min_count=1, preserving NaN when both missing) for 2024_Jul_Dec through "
                "2025_Jul_Dec. Note: the 'with Integrated Battery Storage' column had "
                f"{total_ciso_non_null_battery_solar} non-null CISO observations."
            ),
            "wind_mw": (
                "Raw reported 'Net Generation (MW) from Wind' for 2021_Jan_Jun through "
                "2024_Jan_Jun; sum of 'Net Generation (MW) from Wind without Integrated Battery "
                "Storage' and 'Net Generation (MW) from Wind with Integrated Battery Storage' "
                "(min_count=1, preserving NaN when both missing) for 2024_Jul_Dec through "
                "2025_Jul_Dec. Note: the 'with Integrated Battery Storage' column had "
                f"{total_ciso_non_null_battery_wind} non-null CISO observations."
            ),
            "net_mw": "Derived as demand_mw - solar_mw - wind_mw; left blank when any input is missing.",
            "negative_values_policy": (
                "Actual negative reported generation values are preserved verbatim (no clamping). "
                "Nighttime solar can be slightly negative due to station auxiliary load; "
                "EIA's Adjusted column replaced two slightly negative wind readings in Jan 2021."
            ),
            "missing_values_policy": (
                "No silent interpolation or substitution with EIA Imputed/Adjusted values. "
                "Missing raw hours remain in data/hourly.csv with empty numeric cells so gaps "
                "are explicit and traceable."
            ),
        },
        "data_quality": {
            "utc_timestamp_gaps": _summarize_utc_gaps(output_df),
            "missing_value_blocks": _summarize_missing_blocks(output_df),
            "missing_counts": {
                "demand_mw": int(output_df["demand_mw"].isna().sum()),
                "solar_mw": int(output_df["solar_mw"].isna().sum()),
                "wind_mw": int(output_df["wind_mw"].isna().sum()),
                "net_mw": int(output_df["net_mw"].isna().sum()),
            },
            "negative_value_counts": {
                "demand_mw": neg_demand,
                "solar_mw": neg_solar,
                "wind_mw": neg_wind,
            },
            "non_24_hour_pacific_dates": non_24_days,
            "local_vs_utc_pacific_mismatches": sum(
                s["local_vs_utc_pacific_mismatches"] for s in sources
            ),
            "raw_vs_adjusted_summary": agg_raw_vs_adj,
            "complete_14_22_by_year": _complete_14_22_by_year(output_df),
            "max_net_identity_error_mw": max_arith_err,
        },
        "exclusions": exclusions,
        "sources": sources,
    }
    return output_df, metadata


def _format_mw_series(series: pd.Series) -> pd.Series:
    """Format MW series as exact integers where possible, empty string for NaN."""

    def _fmt(val: Any) -> str:
        if pd.isna(val):
            return ""
        fval = float(val)
        if fval.is_integer():
            return str(int(fval))
        return f"{fval:.6g}"

    return series.map(_fmt)


def write_outputs(
    df: pd.DataFrame,
    metadata: dict[str, Any],
    out_csv: Path = DEFAULT_OUT_CSV,
    out_json: Path = DEFAULT_OUT_JSON,
) -> None:
    """Write normalized hourly CSV and provenance JSON atomically."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    formatted = df[OUTPUT_COLUMNS].copy()
    for col in ("demand_mw", "solar_mw", "wind_mw", "net_mw"):
        formatted[col] = _format_mw_series(formatted[col])

    csv_part = out_csv.with_suffix(out_csv.suffix + ".part")
    formatted.to_csv(csv_part, index=False, lineterminator="\n")
    csv_part.replace(out_csv)

    json_part = out_json.with_suffix(out_json.suffix + ".part")
    json_part.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    json_part.replace(out_json)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch, validate, and normalize 2021-2025 EIA-930 BALANCE files for CISO."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--offline", action="store_true", help="Fail if raw files are not cached.")
    parser.add_argument("--refresh", action="store_true", help="Re-download all raw files.")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=120)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    entries = expected_files()
    resolved = ensure_raw_files(
        args.raw_dir,
        entries,
        offline=args.offline,
        refresh=args.refresh,
        retries=args.retries,
        timeout=args.timeout,
    )
    df, metadata = build_hourly_dataset(resolved)
    write_outputs(df, metadata, out_csv=args.out_csv, out_json=args.out_json)
    print(
        f"Wrote {len(df)} CISO rows ({metadata['output']['date_min']} to "
        f"{metadata['output']['date_max']}, {metadata['output']['missing_value_rows']} missing) "
        f"to {args.out_csv} and provenance to {args.out_json}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
