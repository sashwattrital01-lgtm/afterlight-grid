import json
from datetime import date as Date
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

app = FastAPI(title="Afterlight Grid API", version="1.0.0")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
HOURLY_CSV = DATA_DIR / "hourly.csv"
BACKTEST_CSV = DATA_DIR / "backtest.csv"
SOURCE_JSON = DATA_DIR / "source.json"
METRICS_JSON = DATA_DIR / "metrics.json"

HOURLY_COLUMNS = ("date", "hour", "utc", "demand_mw", "solar_mw", "wind_mw", "net_mw")
HOURLY_NUMERIC = ("demand_mw", "solar_mw", "wind_mw", "net_mw")
BACKTEST_COLUMNS = (
    "date",
    "split",
    "actual_mw",
    "p10_mw",
    "p50_mw",
    "p90_mw",
    "baseline_mw",
    "start_hour",
    "end_hour",
)
BACKTEST_NUMERIC = ("actual_mw", "p10_mw", "p50_mw", "p90_mw", "baseline_mw")
BACKTEST_HOURS = ("start_hour", "end_hour")
DEFAULT_START = Date(2025, 1, 1)
DEFAULT_END = Date(2025, 12, 31)


class Bounds(BaseModel):
    start: str
    end: str


class BacktestRow(BaseModel):
    date: str
    split: str
    actual_mw: float
    p10_mw: float
    p50_mw: float
    p90_mw: float
    baseline_mw: float
    start_hour: int
    end_hour: int
    gap_mw: float


class Summary(BaseModel):
    n: int
    mae_mw: float
    baseline_mae_mw: float
    coverage: float
    exceedances: int
    peak_mw: float
    mean_gap_mw: float
    worst_gap_mw: float
    p90_misses: int


class ReplayResponse(BaseModel):
    bounds: Bounds
    rows: list[BacktestRow]
    summary: Summary
    capacity_mw: float


class HourlyRecord(BaseModel):
    date: str
    hour: int
    utc: str
    demand_mw: float | None
    solar_mw: float | None
    wind_mw: float | None
    net_mw: float | None


class DaysResponse(BaseModel):
    date: str
    hours: list[HourlyRecord]


class EvidenceResponse(BaseModel):
    source: dict[str, Any]
    metrics: dict[str, Any]


def _error(status_code: int, detail: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail=detail)


@app.exception_handler(Exception)
async def _unhandled_exception(_: Request, __: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def _clean_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _read_csv(path: Path, text_columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.read_csv(
        path,
        dtype={column: str for column in text_columns},
        keep_default_na=False,
        na_values=[""],
    )


@lru_cache(maxsize=8)
def _load_hourly(path_key: str, mtime_ns: int, size: int) -> pd.DataFrame:
    frame = _read_csv(Path(path_key), ("date", "utc"))
    missing = [column for column in HOURLY_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("hourly columns missing")

    result = frame.copy()
    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
    utc = pd.to_datetime(frame["utc"], format="ISO8601", utc=True, errors="coerce")
    hours = pd.to_numeric(frame["hour"], errors="coerce")
    if dates.isna().any() or utc.isna().any() or hours.isna().any():
        raise ValueError("hourly identifiers invalid")

    hours_float = hours.astype(float)
    if not hours_float.between(0, 23).all() or not (hours_float % 1 == 0).all():
        raise ValueError("hourly hour invalid")

    result["date"] = dates.dt.strftime("%Y-%m-%d")
    result["hour"] = hours_float.astype(int)
    for column in HOURLY_NUMERIC:
        values = pd.to_numeric(frame[column], errors="coerce")
        if (values.isna() & frame[column].notna()).any():
            raise ValueError("hourly numeric invalid")
        result[column] = values.astype(float)
    result["_utc_sort"] = utc
    return result


def _hourly_snapshot() -> pd.DataFrame:
    path = Path(HOURLY_CSV)
    try:
        stat = path.stat()
    except OSError:
        raise _error(503, "Hourly observations are unavailable") from None
    if not path.is_file():
        raise _error(503, "Hourly observations are unavailable")
    try:
        return _load_hourly(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        raise _error(503, "Hourly observations are invalid") from None


def _load_backtest() -> tuple[pd.DataFrame, Date, Date]:
    path = Path(BACKTEST_CSV)
    try:
        if not path.is_file():
            raise _error(503, "Backtest records are unavailable")
        frame = _read_csv(path, ("date", "split"))
    except HTTPException:
        raise
    except OSError:
        raise _error(503, "Backtest records are unavailable") from None
    except (ValueError, TypeError, KeyError, OverflowError, pd.errors.EmptyDataError):
        raise _error(503, "Backtest records are invalid") from None

    missing = [column for column in BACKTEST_COLUMNS if column not in frame.columns]
    if missing:
        raise _error(503, "Backtest records are invalid")
    if frame.empty:
        raise _error(404, "Backtest records are empty")

    try:
        dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
        if dates.isna().any():
            raise ValueError("backtest date invalid")
        if frame["split"].isna().any() or (frame["split"].str.strip() == "").any():
            raise ValueError("backtest split invalid")

        result = frame.copy()
        result["_day"] = dates.dt.date
        result["date"] = dates.dt.strftime("%Y-%m-%d")
        for column in BACKTEST_NUMERIC:
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.isna().any():
                raise ValueError("backtest numeric invalid")
            result[column] = values.astype(float)
        for column in BACKTEST_HOURS:
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.isna().any():
                raise ValueError("backtest hour invalid")
            values_float = values.astype(float)
            if not values_float.between(0, 23).all() or not (values_float % 1 == 0).all():
                raise ValueError("backtest hour invalid")
            result[column] = values_float.astype(int)
    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError, OverflowError):
        raise _error(503, "Backtest records are invalid") from None

    available_start = min(result["_day"])
    available_end = max(result["_day"])
    return result, available_start, available_end


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise _error(503, "Evidence is unavailable")
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        raise _error(503, "Evidence is invalid") from None
    if not isinstance(payload, dict):
        raise _error(503, "Evidence is invalid")
    return payload


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/v1/evidence", response_model=EvidenceResponse)
def get_evidence() -> dict[str, Any]:
    source = _read_json_object(Path(SOURCE_JSON))
    metrics = _read_json_object(Path(METRICS_JSON))
    return {"source": source, "metrics": metrics}


@app.get("/api/v1/days/{day}", response_model=DaysResponse)
def get_days(day: Date) -> dict[str, Any]:
    frame = _hourly_snapshot()
    if frame.empty:
        raise _error(404, "No hourly observations for that date")
    day_key = day.isoformat()
    subset = frame.loc[frame["date"] == day_key].sort_values("_utc_sort", kind="mergesort")
    if subset.empty:
        raise _error(404, f"No hourly observations for {day_key}")

    hours = []
    records = subset[["date", "hour", "utc", *HOURLY_NUMERIC]].to_dict(orient="records")
    for record in records:
        hours.append(
            {
                "date": str(record["date"]),
                "hour": int(record["hour"]),
                "utc": str(record["utc"]),
                "demand_mw": _clean_float(record["demand_mw"]),
                "solar_mw": _clean_float(record["solar_mw"]),
                "wind_mw": _clean_float(record["wind_mw"]),
                "net_mw": _clean_float(record["net_mw"]),
            }
        )
    return {"date": day_key, "hours": hours}


@app.get("/api/v1/replay", response_model=ReplayResponse)
def get_replay(
    start: Date | None = None,
    end: Date | None = None,
    capacity_mw: float = Query(10000.0, ge=0, le=50000),
) -> dict[str, Any]:
    if start is not None and end is not None and start > end:
        raise _error(422, "start must be on or before end")

    frame, available_start, available_end = _load_backtest()
    query_start = start if start is not None else max(available_start, DEFAULT_START)
    query_end = end if end is not None else min(available_end, DEFAULT_END)
    if query_start > query_end:
        raise _error(400, "No backtest records found for the requested range")

    days = frame["_day"]
    mask = (days >= query_start) & (days <= query_end)
    filtered = frame.loc[mask].sort_values("_day", kind="mergesort")
    if filtered.empty:
        raise _error(400, "No backtest records found for the requested range")

    limit = float(capacity_mw)
    actual = filtered["actual_mw"]
    gap = (actual - limit).clip(lower=0.0)

    n = len(filtered)
    mae = float((actual - filtered["p50_mw"]).abs().mean())
    baseline_mae = float((actual - filtered["baseline_mw"]).abs().mean())
    covered = int(((actual >= filtered["p10_mw"]) & (actual <= filtered["p90_mw"])).sum())

    rows = []
    columns = [*BACKTEST_COLUMNS]
    for record in filtered[columns].to_dict(orient="records"):
        actual_mw = float(record["actual_mw"])
        rows.append(
            {
                "date": str(record["date"]),
                "split": str(record["split"]),
                "actual_mw": actual_mw,
                "p10_mw": float(record["p10_mw"]),
                "p50_mw": float(record["p50_mw"]),
                "p90_mw": float(record["p90_mw"]),
                "baseline_mw": float(record["baseline_mw"]),
                "start_hour": int(record["start_hour"]),
                "end_hour": int(record["end_hour"]),
                "gap_mw": max(0.0, actual_mw - limit),
            }
        )

    return {
        "bounds": {"start": available_start.isoformat(), "end": available_end.isoformat()},
        "rows": rows,
        "summary": {
            "n": n,
            "mae_mw": round(mae, 2),
            "baseline_mae_mw": round(baseline_mae, 2),
            "coverage": round(covered / n, 4),
            "exceedances": int((gap > 0).sum()),
            "peak_mw": float(actual.max()),
            "mean_gap_mw": round(float(gap.mean()), 2),
            "worst_gap_mw": float(gap.max()),
            "p90_misses": int((actual > filtered["p90_mw"]).sum()),
        },
        "capacity_mw": limit,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
