# Afterlight Uncertainty Audit

Source: `data/backtest.csv`

## Split: Test (n=361)

- **Model MAE:** 2196.78 MW
- **Baseline MAE:** 2511.78 MW
- **MAE Improvement (Baseline - Model):** 315.00 MW
- **80% Interval Coverage:** 68.70%
- **Upper Miss Rate (Actual > P90):** 19.39%

### Paired-Difference Uncertainty (Baseline MAE - Model MAE)
Computed via 2000 deterministic moving-block bootstrap replicates.

| Block Size | 5th Pct | Median | 95th Pct |
|------------|---------|--------|----------|
| 7 rows | 142.26 | 351.24 | 563.43 |
| 28 rows | 167.78 | 408.73 | 639.57 |

### Seasonal Performance

| Season | Count | Coverage | Upper Miss |
|--------|-------|----------|------------|
| Fall | 89 | 66.3% | 11.2% |
| Spring | 90 | 62.2% | 30.0% |
| Summer | 92 | 81.5% | 10.9% |
| Winter | 90 | 64.4% | 25.6% |

## Split: Validation (n=362)

- **Model MAE:** 1850.40 MW
- **Baseline MAE:** 2467.96 MW
- **MAE Improvement (Baseline - Model):** 617.57 MW
- **80% Interval Coverage:** 76.24%
- **Upper Miss Rate (Actual > P90):** 15.19%

### Paired-Difference Uncertainty (Baseline MAE - Model MAE)
Computed via 2000 deterministic moving-block bootstrap replicates.

| Block Size | 5th Pct | Median | 95th Pct |
|------------|---------|--------|----------|
| 7 rows | 404.82 | 626.26 | 852.19 |
| 28 rows | 357.85 | 615.33 | 896.82 |

### Seasonal Performance

| Season | Count | Coverage | Upper Miss |
|--------|-------|----------|------------|
| Fall | 87 | 79.3% | 11.5% |
| Spring | 92 | 75.0% | 18.5% |
| Summer | 92 | 78.3% | 15.2% |
| Winter | 91 | 72.5% | 15.4% |

## Data Integrity and Gaps

### Missing Dates in Backtest
Total missing: 8
- 2024-11-01
- 2024-11-02
- 2024-11-08
- 2024-11-09
- 2025-03-08
- 2025-03-15
- 2025-11-01
- 2025-11-08

### Bootstrap Block Notes
- Row blocks represent **adjacent observed rows** in the backtest CSV.
- Explicitly note that any date gaps in the series result in **non-contiguous calendar blocks**; the bootstrap treats these as observed adjacent rows.
- Moving block size is 7 or 28 observed rows, not calendar days, to respect contiguous observations.