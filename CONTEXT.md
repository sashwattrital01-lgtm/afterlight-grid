# Afterlight Grid

Read this file and ARCHITECTURE.md before work. Check Git status. Work only on the assigned module in your own checkout. Leave other projects alone. Never publish, open a PR or send secrets. The integrating maintainer owns main and all UI work. End by recording files, commands, schemas, tests and limitations under your heading below. Use an isolated feature branch for each contribution. No network in unit tests.

## Decision and evidence

A capacity planner explores how much the evening net load rose over three hours in the California Independent System Operator balancing area (EIA code CISO). Compare a historical planning forecast with actual ramps. Vary a hypothetical limit in MW per three hours. An exceedance measures a gap to that assumption, never a blackout, reserve violation or dollar saving. Label all dates as Pacific hour-ending. Educational retrospective only.

## Shared contracts

Use Python 3.11, uv, numpy, pandas, scikit-learn, fastapi, uvicorn, httpx, tzdata, pytest and Ruff. Repository-root package `afterlight/`. Modules must be runnable as `python -m afterlight.<module>`. Paths resolve from repo root. Commit small derived CSVs, JSON provenance and scorecards. Ignore raw bulk files. Tests may construct fixtures, production must use measured values only.

1. **Data** owns `afterlight/ingest.py`, `data/hourly.csv`, `data/source.json`, `tests/test_ingest.py`. Fetch US EIA-930 half-year BALANCE CSVs for 2021–2025. Validate and cache, handle 2025 fuel column changes, retain CISO only. Use UTC to derive Pacific dates including DST. Output columns **date,hour,utc,demand_mw,solar_mw,wind_mw,net_mw**. ISO dates, hour 0–23 is local end instant, utc is ISO UTC timestamp. Net = demand − solar − wind. Capture source URLs, SHA-256s, gaps, exclusions and field choices. Preserve actual observations. No silent interpolation. Include full days where possible.
2. **Model** owns `afterlight/model.py`, `tests/test_model.py`, `data/backtest.csv`, `data/metrics.json`. Input hourly.csv. Target = maximum signed rise net[h] − net[h−3] over h=17,18,19,20,21,22 on a complete 14–22 Pacific date. Tie break earliest. Forecast using only calendar and lagged observations dated D−7 or earlier by calendar day. Fit quantiles .10/.50/.90. Compare previous week's same weekday ramp. Train through 2023, validate on 2024, freeze before testing on 2025. Export exactly **date,split,actual_mw,p10_mw,p50_mw,p90_mw,baseline_mw,start_hour,end_hour** for valid 2024 and 2025 dates (`validation` and `test`). Include split metrics, counts and exclusions. Do not require retraining to run app. See ARCHITECTURE.md.
3. **Service** owns `afterlight/api.py`, `tests/test_api.py`. FastAPI app `afterlight.api:app`. Read both CSVs, JSON metadata and metrics at runtime. GET `/api/v1/replay` with optional ISO start,end (inclusive, default full 2025) and capacity_mw (default 10000, 0–50000). Return JSON with keys `bounds` {start,end} for full available backtest, `rows` ascending list of backtest records with added gap_mw=max(0,actual−capacity), `summary` {n,mae_mw,baseline_mae_mw,coverage,exceedances,peak_mw,mean_gap_mw,worst_gap_mw,p90_misses} over filter (coverage fraction, mean gap across ALL dates, misses count actual>p90), `capacity_mw`. GET `/api/v1/days/{date}` returns {date,hours} with all hourly records sorted UTC for date. GET `/api/v1/evidence` returns {source,metrics} from JSON files. GET `/health`. Reject invalid or empty ranges clearly. Real endpoints, no live upstream needed. No frontend routing needed here.
4. **Analysis** owns `afterlight/eda.py`, `docs/analysis.md`, `tests/test_eda.py`. Reproducible seasonal and weekday comparisons, tail statistics, missingness, uncertainty and limitations, use hourly.csv. Keep model selection independent of test period. 
5. **Foundation and QA** owns `pyproject.toml`, `uv.lock`, `afterlight/__init__.py`, `tests/test_integration.py`, `.github/workflows/ci.yml`. Lock deps, test real service against files, cover leakage and invariants. No Docker or UI dependency until those exist.

## Handoffs

### Data

### Model

### Service

### Analysis

### Foundation and QA

### Interface and verification
