# Afterlight Grid

[![Verify](https://github.com/sashwattrital01-lgtm/afterlight-grid/actions/workflows/ci.yml/badge.svg)](https://github.com/sashwattrital01-lgtm/afterlight-grid/actions/workflows/ci.yml)

A capacity planner needs to know when the evening rise in California's net load would exceed an assumed three-hour limit. Pick a date, inspect the underlying hourly observations and compare the forecast with what actually happened.

![Afterlight Grid interactive dashboard](docs/overview.png)

[Mobile view](docs/mobile.png) · [Architecture and reproduction notes](ARCHITECTURE.md) · [Data and API contract](CONTEXT.md)

## What the backtest shows

**The model lowered mean absolute error by 12.5% in 2025, but missed the upper tail too often.** Across 361 scored evenings, the median forecast missed by 2,197 MW on average, against 2,512 MW for the same weekday a week earlier. Only 68.7% of observations fell in the nominal 80% band. Seventy evenings exceeded the upper estimate. In spring, 30% exceeded it.

At a hypothetical 17 GW limit, 61 evenings were above capacity. The largest rise was 20.679 GW from 17:00 to 20:00 Pacific on 5 October. That leaves a 3.679 GW planning gap. These comparisons do not establish a reserve violation or an outage.

## Try a decision

Start with the 2025 test year. Select **Show inputs** on October 5 to separate demand from solar and wind. Move capacity to 21 GW and verify that the historical rise stays fixed as the gap goes to zero. Use **Records** to open another evening.

Use the date picker or its two sliders to narrow the evaluation window. Hover a chart or focus it and use the arrow keys. Press Enter on the history chart to select a record. **Export** downloads the current selection as CSV or a one-page PDF with assumptions and model results. **Method** compares errors on the same observations.

## Run locally

The checked-in snapshot supports offline analysis after installation. Use Python 3.11, uv, Node.js 24 and npm. On Windows, `./run.ps1` installs the locked dependencies, builds the client and starts the server. The equivalent commands work across platforms.

```sh
git clone https://github.com/sashwattrital01-lgtm/afterlight-grid.git
cd afterlight-grid
uv sync --locked --python 3.11
npm --prefix web ci
npm --prefix web run build
uv run --locked uvicorn serve:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000) or [interactive API documentation](http://127.0.0.1:8000/docs). Request [an example scenario](http://127.0.0.1:8000/api/v1/replay?start=2025-01-01&end=2025-12-31&capacity_mw=17000) or inspect [evaluation metadata](http://127.0.0.1:8000/api/v1/evidence).

### Docker

```sh
docker build -t afterlight-grid .
docker run --rm -p 127.0.0.1:8000:8000 afterlight-grid
```

The image bundles the compiled client, service and snapshot for one origin. It runs as a non-root user. The health endpoint is `/health`.

## Data and methods

For each Pacific hour ending at $t$, net load is $N_t=D_t-S_t-W_t$. The daily target is

$$R_d=\max_{h\in\{17,\ldots,22\}}(N_{d,h}-N_{d,h-3}).$$

A tie goes to the earliest window. Each evening must have nine measured values from 14:00 through 22:00 and a valid comparison exactly seven calendar days earlier. Of 365 dates in 2025, two lacked an evening target and another two lacked a weekly comparison.

Three gradient-boosted regressors minimize quantile loss on deviations from the median of prior same-weekday ramps. The features include seasonal sine and cosine, weekday, the previous week's ramp and summary statistics from up to four previous weeks. Training ends on December 25, 2023. The model stays fixed through 2024 validation and 2025 testing. Forecasts are sorted to remove quantile crossings.

The [source manifest](data/source.json) records 43,823 hourly rows from ten [US EIA-930 balance files](https://www.eia.gov/electricity/930-content/about.html) for CISO, 2021–2025, retrieved December 2026. The pipeline preserves 106 rows with missing measurements, respects daylight saving transitions and reconciles the mid-2024 change in renewable generation columns. The extract can contain revisions. Rooftop solar is outside measured utility-scale generation.

See the [exploratory study](docs/analysis.md), [scorecard](data/metrics.json) and [paired error audit](docs/uncertainty.md). The audit resamples 7 or 28 adjacent scored rows and reports the 5th and 95th percentiles. Blocks can span missing dates.

## Architecture

```mermaid
flowchart LR
    A["EIA-930"] --> B["Retry, cache and validate"]
    B --> C["Dated observations"]
    C --> D["EDA and quality checks"]
    C --> E["Forecast and baseline"]
    E --> F["Out-of-sample records"]
    F --> G["FastAPI scenarios"]
    G --> H["React and TypeScript"]
    H --> I["CSV and PDF"]
```

### Reproduce the analysis

Run from the repository root after installation. Rebuilding can fetch historical files and replace derived outputs. A changed upstream snapshot can produce different results. Use a separate checkout to preserve the published analysis.

```sh
uv run --locked python -m afterlight.ingest
uv run --locked python -m afterlight.eda
uv run --locked python -m afterlight.model
uv run --locked python -m afterlight.uncertainty
```

### Verify the build

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
cd web
npm ci
npm run build
npx playwright install chromium
npm test
```

Playwright launches the real service on a temporary local port. To refresh the screenshots, run the final command with `CAPTURE=1` in the environment. For a hosted demo, deploy the container on port 8000 and check both the dashboard and the health endpoint before adding the public demo link here. This repository provides a local demo.
