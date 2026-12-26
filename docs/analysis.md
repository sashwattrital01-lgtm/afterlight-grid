# Exploratory Analysis — CISO Evening Net-Load Ramps (2021–2025)

> Generated reproducibly by `python -m afterlight.eda` from `data/hourly.csv`.
> **Scope & independence:** All distributional, seasonal, weekday, tail, and lag-baseline
> analysis used to inform modeling comes strictly from **2021–2023 (training)** with a
> separate **2024 (validation)** snapshot. The **2025 (test)** period is inspected only for
> data integrity, DST structure, and target-completeness counts so model selection remains
> independent of the test period.
>
> **Units & interpretation:** All power and ramp values use **MW**. All dates and hours are
> **Pacific hour-ending** (`America/Los_Angeles`, derived from UTC). Hypothetical ramp-limit
> exceedances measure only a gap to an assumed threshold—never blackouts, reserve violations,
> or dollar savings. Educational retrospective only.

## 1. Data coverage, schema shift, and missingness (2021–2025)

- **Hourly records in `data/hourly.csv`:** 43,823 rows across 1,826 Pacific dates (`utc` timestamp gaps: 0).
- **Missing raw MW rows (preserved blank, never interpolated):** 106 (0.242%).
- **Valid complete 14–22 Pacific target dates:** 1,821 total (train 2021–2023: 1,094, validation 2024: 364, test 2025: 363); excluded incomplete dates: 5.
- **DST non-24-hour dates:** `2021-01-01` (23h), `2021-03-14` (23h), `2021-11-07` (25h), `2022-03-13` (23h), `2022-11-06` (25h), `2023-03-12` (23h), `2023-11-05` (25h), `2024-03-10` (23h), `2024-11-03` (25h), `2025-03-09` (23h), `2025-11-02` (25h).

| Year | Rows | Dates | Missing rows | Missing % | Neg. solar hrs | Neg. wind hrs | Complete 14–22 dates | Excluded dates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2021 | 8,759 | 365 | 5 | 0.06% | 4,161 | 2 | 365 | — |
| 2022 | 8,760 | 365 | 3 | 0.03% | 2,985 | 0 | 365 | — |
| 2023 | 8,760 | 365 | 2 | 0.02% | 3,326 | 0 | 364 | 2023-10-31 |
| 2024 | 8,784 | 366 | 48 | 0.55% | 2,750 | 0 | 364 | 2024-11-01, 2024-11-02 |
| 2025 | 8,760 | 365 | 48 | 0.55% | 3,655 | 0 | 363 | 2025-03-08, 2025-11-01 |

Key raw-data findings:
- **Schema change in mid-2024 (carried into 2025):** Beginning with `EIA930_BALANCE_2024_Jul_Dec.csv`, EIA expanded the header from 44 to 65 columns and split Solar/Wind into *without* and *with* Integrated Battery Storage. For CISO, the `with Integrated Battery Storage` columns contain 0 non-null observations across 2024H2–2025H2.
- **Major missing blocks:** Three 24–48 hour blocks occur in `2024-11-01`–`2024-11-02` (48h), `2025-03-08` (24h), and `2025-11-01` (24h). Note that `2024-11-02` is missing even in EIA's `(Adjusted)` column; `2024-11-01`, `2025-03-08`, and `2025-11-01` are populated only in EIA's `(Imputed)`/`(Adjusted)` columns, which ingestion deliberately excludes to preserve measured values.
- **Boundary exclusion:** `EIA930_BALANCE_2025_Jul_Dec.csv` ends with `2026-01-01T08:00:00Z` (Pacific `2026-01-01` hour-ending 0, corresponding to EIA Data Date `12/31/2025`, Hour Number `24`), excluded from `data/hourly.csv` and recorded in `data/source.json`.
- **Negative reported generation:** Nighttime solar readings are frequently negative (station auxiliary load); two Jan 2021 wind readings are `-22 MW` and `-29 MW`. Raw measurements are retained verbatim.

## 2. Training-period distribution (2021–2023)

Across **n = 1,094** valid training days (excluding only `2023-10-31`, which is missing raw hour-ending 14):

- **Mean ramp:** 12,159 MW (95% bootstrap CI: 11,999–12,321 MW)
- **Median (p50):** 12,547 MW (95% bootstrap CI: 12,365–12,739 MW); IQR: 3,500 MW (10,532–14,032 MW)
- **Upper tail:** p90 = 15,267 MW (95% CI: 15,063–15,475), p95 = 16,031 MW (95% CI: 15,731–16,267), p99 = 17,502 MW, max = 19,057 MW
- **Range:** 1,975 MW to 19,057 MW

### 2.1 Year-over-year shift within training (2021–2023)

| Year | Valid days | Mean (MW) | Median (MW) | Std (MW) | p90 (MW) | p95 (MW) | Max (MW) | Mean peak solar 14–22 (MW) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 365 | 11,304 | 11,620 | 2,331 | 14,005 | 14,815 | 16,320 | 9,700 |
| 2022 | 365 | 12,263 | 12,690 | 2,484 | 14,892 | 15,348 | 16,908 | 10,475 |
| 2023 | 364 | 12,912 | 13,476 | 3,071 | 16,349 | 17,074 | 19,057 | 10,913 |

### 2.2 Seasonal comparison (2021–2023)

| Season | n | Mean (MW) | Median (MW) | IQR (MW) | p90 (MW) | p95 (MW) | Max (MW) | Modal end hour | Mean peak solar (MW) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Winter (DJF) | 270 | 10,692 | 11,242 | 4,748 | 14,356 | 15,099 | 16,320 | 18 | 7,982 |
| Spring (MAM) | 276 | 12,932 | 13,130 | 2,425 | 15,288 | 15,726 | 17,097 | 20 | 10,436 |
| Summer (JJA) | 276 | 11,916 | 11,914 | 3,300 | 14,931 | 15,690 | 17,801 | 20 | 12,127 |
| Fall (SON) | 272 | 13,079 | 13,153 | 3,031 | 16,394 | 17,177 | 19,057 | 19 | 10,860 |

### 2.3 Weekday vs. weekend comparison (2021–2023)

- **Weekdays (Mon–Fri, n=780):** mean 11,980 MW, median 12,366 MW, p90 15,082 MW.
- **Weekends (Sat–Sun, n=314):** mean 12,603 MW, median 12,850 MW, p90 15,753 MW.

| Weekday | n | Mean (MW) | Median (MW) | p10 (MW) | p90 (MW) | Max (MW) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monday | 156 | 11,804 | 12,311 | 7,838 | 15,119 | 17,498 |
| Tuesday | 155 | 12,015 | 12,498 | 8,352 | 15,150 | 17,554 |
| Wednesday | 156 | 12,195 | 12,458 | 8,874 | 15,426 | 18,788 |
| Thursday | 156 | 11,969 | 12,432 | 8,086 | 14,952 | 17,940 |
| Friday | 157 | 11,920 | 12,114 | 8,099 | 14,863 | 18,298 |
| Saturday | 157 | 12,345 | 12,690 | 8,669 | 15,490 | 19,057 |
| Sunday | 157 | 12,862 | 13,128 | 9,695 | 15,950 | 18,902 |

### 2.4 Peak ramp end-hour distribution (2021–2023)

Pacific hour-ending `h` maximizing `net[h] − net[h−3]` (earliest tie-break):

| End hour (Pacific) | Interval | Count | Share |
| --- | --- | ---: | ---: |
| 17:00 | 14:00→17:00 | 63 | 5.8% |
| 18:00 | 15:00→18:00 | 259 | 23.7% |
| 19:00 | 16:00→19:00 | 412 | 37.7% |
| 20:00 | 17:00→20:00 | 318 | 29.1% |
| 21:00 | 18:00→21:00 | 42 | 3.8% |
| 22:00 | 19:00→22:00 | 0 | 0.0% |

### 2.5 Tail statistics & hypothetical 3-hour limit gaps (2021–2023)

Exceedance counts measure days where observed 3-hour ramp exceeded an illustrative MW threshold—**not** blackouts, reserve violations, or costs.

| Hypothetical limit (MW/3h) | Exceedance days | Share | Mean gap (all days, MW) | Worst gap (MW) |
| ---: | ---: | ---: | ---: | ---: |
| 8,000 | 1002 | 91.6% | 4,303 | 11,057 |
| 10,000 | 878 | 80.3% | 2,559 | 9,057 |
| 12,000 | 633 | 57.9% | 1,156 | 7,057 |
| 14,000 | 276 | 25.2% | 317 | 5,057 |
| 16,000 | 56 | 5.1% | 46 | 3,057 |

Top 5 steepest evening net-load ramps in 2021–2023:

| Date | Day | Season | Ramp (MW) | Window (Pacific) | Peak demand 14–22 (MW) | Peak solar 14–22 (MW) |
| --- | --- | --- | ---: | --- | ---: | ---: |
| 2023-10-07 | Sat | Fall (SON) | 19,057 | 16→19 | 34,202 | 13,441 |
| 2023-10-15 | Sun | Fall (SON) | 18,902 | 16→19 | 29,420 | 12,631 |
| 2023-09-24 | Sun | Fall (SON) | 18,808 | 16→19 | 28,782 | 14,019 |
| 2023-10-04 | Wed | Fall (SON) | 18,788 | 16→19 | 33,144 | 13,138 |
| 2023-10-06 | Fri | Fall (SON) | 18,298 | 16→19 | 36,823 | 13,406 |

### 2.6 Calendar D−7 same-weekday persistence diagnostic (2021–2023)

Using strict calendar-day lookup (`D − 7 days`, never row shifting across missing dates):

- Matched pairs: 1,086 / 1,094 (missing lag: 8)
- MAE: 2,317 MW | Median |error|: 1,755 MW | p90 |error|: 5,352 MW
- Signed bias: 0 MW | Signed error 10–90% range: -3,848 to 3,538 MW

## 3. Validation snapshot (2024 — separated from training)

- **Valid days:** 364 (excluded: `2024-11-01`, `2024-11-02` due to missing raw hours).
- **Mean:** 13,557 MW | **Median:** 14,037 MW | **p90:** 16,383 MW | **Max:** 18,487 MW
- **D−7 persistence (matched 355/364, missing lag: 9):** MAE 2,455 MW, signed 10–90% error -4,023 to 3,773 MW.

| Season | n | Mean (MW) | Median (MW) | p90 (MW) | Max (MW) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Winter (DJF) | 91 | 11,559 | 12,235 | 14,810 | 16,690 |
| Spring (MAM) | 92 | 14,416 | 14,752 | 16,749 | 18,462 |
| Summer (JJA) | 92 | 14,178 | 14,653 | 16,227 | 17,771 |
| Fall (SON) | 89 | 14,070 | 14,319 | 16,778 | 18,487 |

## 4. Test period (2025) — integrity gate only

To keep model selection independent of the test period, no 2025 ramp magnitudes or
distributions are summarized here. Only structural integrity is checked:

- **Valid complete 14–22 target dates:** 363 / 365
- **Excluded dates (missing raw hours):** `2025-03-08` (null_net_mw), `2025-11-01` (null_net_mw)
- **DST transitions verified:** `2025-03-09` (23h, hour 2 absent), `2025-11-02` (25h, hour 1 repeated with distinct UTC timestamps).

## 5. Uncertainty and limitations

1. **Behind-the-meter (BTM) solar excluded:** EIA-930 reports grid-scale demand and utility-scale solar/wind. Rooftop solar lowers reported `demand_mw` directly and shifts the evening ramp without appearing in `solar_mw`.
2. **Historical extract revisions:** Six-month EIA-930 archives can contain post-hoc revisions. Even with the 7-calendar-day feature cutoff, this is a **pseudo-out-of-sample** retrospective evaluation.
3. **Non-stationarity from solar and battery buildout:** Rising utility solar capacity between 2021 and 2024 shifts both the magnitude and the seasonal peak of 3-hour evening ramps. A static D−7 baseline or uncalibrated training-period quantile model may under-cover upper tails during rapid spring/summer transitions.
4. **Uncertainty in upper tails:** Bootstrap 95% confidence intervals assume independent days; strong serial and seasonal autocorrelation means effective sample size is smaller, so true tail uncertainty is wider than i.i.d. CIs suggest.
5. **Missingness and schema change:** Four major missing raw dates (`2024-11-01`, `2024-11-02`, `2025-03-08`, `2025-11-01`) plus single-hour gaps create missing targets and missing D−7 lags (never bridged by row-shift). The 2024H2 battery-storage column split currently contributes 0 non-null CISO `with Integrated Battery Storage` values, though standalone grid batteries can still alter reported `Demand (MW)`.
6. **Boundary and DST caveats:** `2021-01-01` lacks hour-ending 0 (present in the 2020H2 archive, outside 2021–2025), and `2026-01-01` hour-ending 0 is excluded. DST changes affect hours 1–3 only and do not interrupt the 14–22 ramp window.
7. **Planning assumption only:** Hypothetical MW/3h limits are sensitivity parameters; they do not measure grid reliability, ramping reserves, or economic losses.
