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

- **Branch:** `feat/eia-ingestion`
- **Files:** `afterlight/ingest.py`, `data/hourly.csv` (2.44 MB), `data/source.json`, `tests/test_ingest.py`
- **Commands:**
  - `uv run --no-project --python 3.11 --with pandas --with tzdata python -m afterlight.ingest` (downloads/caches raw CSVs into ignored `data/raw/`; supports `--offline`, `--refresh`, `--retries`, `--timeout`)
  - `uv run --no-project --python 3.11 --with pandas --with tzdata --with pytest python -m pytest tests/test_ingest.py -v`
  - `uv run --no-project --python 3.11 --with ruff ruff check afterlight/ingest.py tests/test_ingest.py`
- **Schema:** Exact columns `date,hour,utc,demand_mw,solar_mw,wind_mw,net_mw`; 43,823 rows spanning Pacific dates `2021-01-01` through `2025-12-31` (`2021-01-01T09:00:00Z` to `2026-01-01T07:00:00Z`), sorted strictly ascending by `utc`, `hour` 0–23 local Pacific end instant derived from UTC (`America/Los_Angeles`). Zero local-vs-UTC mismatches across all 43,824 raw CISO rows; `max_net_identity_error_mw = 0.0`.
- **Schema shift & field choices:** EIA changed BALANCE CSV headers starting `EIA930_BALANCE_2024_Jul_Dec.csv` (44 → 65 columns, splitting Solar/Wind into *without* and *with* Integrated Battery Storage; carried into `2025_Jan_Jun` and `2025_Jul_Dec`). CISO has 0 non-null observations in the `with Integrated Battery Storage` columns across 2024H2–2025H2; ingestion sums `without` + `with` with `min_count=1` (preserving NaN when both missing). Raw reported `Demand (MW)` and unadjusted Solar/Wind are kept verbatim (no EIA `(Imputed)`/`(Adjusted)` substitution; avoids EIA's typo `'Solar witho Integrated Battery Storage (Adjusted)'`). Nighttime negative solar (16,877 rows) and Jan 2021 negative wind (2 rows: `-22 MW`, `-29 MW`) are preserved as measured.
- **Coverage, gaps & exclusions:** 0 UTC timestamp gaps; 106 raw-missing rows (0.242%) retained as blank numeric cells (no silent interpolation): single-hour gaps in 2021 (5), 2022 (3), 2023 (2), plus 48h block `2024-11-01`–`2024-11-02` (`2024-11-03T07:00:00Z` = `2024-11-03` hour 0), 24h block `2025-03-08` (through `2025-03-09` hour 0), and 24h block `2025-11-01` (through `2025-11-02` hour 0). `2024-11-02` is also missing in EIA `(Adjusted)`. Boundary exclusion: 1 row `2026-01-01T08:00:00Z` (Pacific `2026-01-01` hour 0, EIA Data Date `12/31/2025` Hour Number 24) excluded and documented in `data/source.json`. DST days verified: spring-forward 23h (hour 2 absent), fall-back 25h (hour 1 repeated with distinct UTC timestamps). Complete 14–22 Pacific target dates: 2021=365, 2022=365, 2023=364, 2024=364, 2025=363 (total 1,821).
- **Tests & lint:** 6/6 unit tests passing offline in `tests/test_ingest.py`; `ruff check` clean.
- **Limitations:** `2021-01-01` lacks hour-ending 0 (present in 2020H2, outside 2021–2025). Raw bulk CSVs (~440 MB) stay ignored under `data/raw/`. EIA six-month archives are historical extracts that may contain post-hoc revisions.

### Model

- Files: afterlight/model.py, tests/test_model.py. From the repository root, run `uv run --locked python -m pytest tests/test_model.py`, then `uv run --locked python -m afterlight.model`.
- Input: data/hourly.csv (Pacific hour-ending date, hour, net_mw). All nine hours 14–22 must be observed; start_hour and end_hour describe the earliest window attaining the maximum signed three-hour rise.
- Forecast: three fixed quantile regressors fit through 2023-12-25 inclusive, with no validation or test refit. Features use day of year, weekday, required D−7 ramp, and median, median absolute deviation and count over observed D−7/14/21/28 ramps. Sort each date’s quantiles before scoring.
- data/backtest.csv: date,split,actual_mw,p10_mw,p50_mw,p90_mw,baseline_mw,start_hour,end_hour. Dates are ascending ISO dates; validation=2024, test=2025.
- data/metrics.json: fit_through and splits.{train,validation,test}. Every split reports calendar_days, n and mutually exclusive exclusions (fit embargo first, incomplete target second, missing D−7 third). Validation and test also report paired MAEs, pinball loss per quantile, mean interval width, inclusive coverage fraction and strict upper misses.
- Limitations: EIA extracts can include later revisions. Coverage is retrospective and conditional on scorable days; the nominal 80% interval carries no coverage guarantee.

### Service

**Service (feat/service, staged in work/afterlight-review):** Files `afterlight/api.py`, `tests/test_api.py`. FastAPI app `afterlight.api:app` with `GET /health` → `{status}`, `GET /api/v1/replay?start&end&capacity_mw` → `{bounds{start,end}, rows[{date,split,actual_mw,p10_mw,p50_mw,p90_mw,baseline_mw,start_hour,end_hour,gap_mw}], summary{n,mae_mw,baseline_mae_mw,coverage,exceedances,peak_mw,mean_gap_mw,worst_gap_mw,p90_misses}, capacity_mw}` (default full 2025, inclusive typed ISO `date` params, capacity 0–50000, `gap_mw=max(0,actual−capacity)`, gap mean across all filtered dates), `GET /api/v1/days/{date}` → `{date, hours[{date,hour,utc,demand_mw,solar_mw,wind_mw,net_mw}]}` sorted by UTC (blank numeric CSV cells such as the 106 raw-missing rows serialize as `null`, never 0), and `GET /api/v1/evidence` → `{source, metrics}` from the JSON files. Invalid dates and reversed ranges → 422, empty/unmatched replay ranges → 400 (empty backtest file → 404), unavailable, malformed or schema-invalid CSV/JSON → 503 with generic detail (no exception text or filesystem paths); paths are module-relative (`BASE_DIR/data/…`) and hourly CSV reads are mtime/size-keyed LRU-cached. Commands in the project root: `uv run --locked ruff format afterlight/api.py tests/test_api.py`, `uv run --locked ruff check afterlight/api.py tests/test_api.py`, `uv run --locked pytest -q tests/test_api.py` (26 passed).

### Analysis

- **Branch:** `feat/eia-ingestion`
- **Files:** `afterlight/eda.py`, `docs/analysis.md`, `tests/test_eda.py`
- **Commands:**
  - `uv run --no-project --python 3.11 --with pandas --with tzdata python -m afterlight.eda`
  - `uv run --no-project --python 3.11 --with pandas --with tzdata --with pytest python -m pytest tests/test_eda.py -v`
  - `uv run --no-project --python 3.11 --with ruff ruff check afterlight/eda.py tests/test_eda.py`
- **Methodology & test-set independence:** Reads `data/hourly.csv` and `data/source.json`. Computes evening 3-hour ramp `max_{h=17..22}(net[h] - net[h-3])` on complete 14–22 Pacific dates (earliest tie-break). Distributional, seasonal, weekday, peak-hour, hypothetical MW-limit exceedance, bootstrap 95% CI, and calendar `D-7` persistence diagnostics are computed on **2021–2023 (training, n=1,094)** with a separate **2024 (validation, n=364)** snapshot. For **2025 (test)**, only data integrity, DST structure, missing dates (`2025-03-08`, `2025-11-01`), and target-completeness counts (`363/365`) are reported so model selection remains independent of the test period.
- **Key findings (training 2021–2023):** Mean ramp 12,159 MW (p50 12,547 MW, p90 15,267 MW, p95 16,031 MW, max 19,057 MW on `2023-10-07`). Annual mean rose from 11,304 MW (2021) to 12,912 MW (2023) alongside rising peak solar (9,700 → 10,913 MW). Fall (p90 16,394 MW) and Spring (median 13,130 MW) show the steepest ramps; weekends exceed weekdays on average (12,603 vs 11,980 MW). Modal peak end hour is 19:00 Pacific (37.7%). Strict calendar `D-7` persistence achieves MAE 2,317 MW on 2021–2023 (n=1,086 matched, 8 missing lag) and 2,455 MW on 2024 (n=355 matched, 9 missing lag).
- **Tests & lint:** 5/5 unit tests passing offline in `tests/test_eda.py` (including a sentinel test proving 2025 target ramps never appear in `docs/analysis.md`); `ruff check` clean.
- **Limitations:** Behind-the-meter rooftop solar is outside EIA-930 accounting; six-month extracts may carry revisions (pseudo-out-of-sample); i.i.d. bootstrap CIs understate uncertainty under serial/seasonal autocorrelation; rapid solar/battery buildout creates non-stationarity across years; hypothetical MW/3h limits are sensitivity assumptions only.

### Foundation and QA

OpenCode supplied independent checks for the EIA extract. They verify UTC ordering, Pacific clock changes, the first day of coverage, year boundaries, explicit missing rows, fuel measurements and the net-load identity against the source manifest. Run `uv run --locked pytest tests/test_source_quality.py`.

Copilot supplied the uv project, CI and independent replay checks. The integration suite recomputes three-hour rises, the weekly comparator, scenario gaps and aggregate scores from the two CSVs. Use `uv sync --locked --python 3.11` then `uv run --locked pytest`. The integration pass added the test client's HTTP dependency and grouped the verification by day so the full historical extract is scanned once.

### Interface and verification

The uncertainty analysis reads the existing backtest with `uv run --locked python -m afterlight.uncertainty`. For each split it reports season-level coverage and resamples contiguous groups of 7 or 28 scored rows. See docs/uncertainty.md for the 5th and 95th percentiles of the paired difference in absolute error, along with gaps in the calendar.

## Web application

The lead implemented the React and TypeScript client in `web/src`. The scenario controls query the service with the selected assumptions. The record explorer, case view, charts and exports share a single response. `serve.py` mounts compiled assets after the API routes. Run `npm --prefix web run build` and `npm --prefix web test` to exercise the production bundle.
