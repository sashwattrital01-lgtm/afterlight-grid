# Architecture and validation

The comparison unit is a Pacific calendar day in the CISO balancing area. All power values use MW. The ramp is a difference in MW over a fixed three-hour interval. Solar and wind are the quantities reported to EIA. Behind-the-meter production is outside this accounting boundary.

```mermaid
flowchart LR
    A[US EIA-930 reports] --> B[Validated local cache]
    B --> C[CISO hourly observations]
    C --> D[Exploratory analysis]
    C --> E[Daily targets and calendar lags]
    E --> F[Quantile forecasts and weekly baseline]
    F --> G[Backtest and scorecard]
    C --> H[FastAPI]
    G --> H
    H --> I[React replay and capacity scenarios]
    I --> J[Filtered CSV and PDF]
```

## Boundaries

- [EIA source and publication timing](https://www.eia.gov/electricity/930-content/about.html). Use the [six-month balance file](https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2024_Jan_Jun.csv) naming pattern. Check changes in fuel definitions and records around both clock changes. Store source facts separately from derived calculations.
- Use an as-of feature cutoff of seven calendar days to allow for delayed publication. The source is a historical extract and can contain revisions. This is a pseudo-out-of-sample evaluation. At a train/evaluation boundary, respect the same information delay on fitted targets. Treat missing D−7 as missing, never shift by row number across a hole.
- Compare against the previous week's same-day observation on identical dates. Report median absolute prediction **loss as mean absolute error of the median forecast**, quantile pinball loss, empirical 10–90% coverage, width and upper-tail misses. Compare validation and test separately. Keep weaker results visible. No tuning on 2025. Fit any preprocessing only on authorized training dates.
- Give the browser observed and predicted records through the service. Keep a single definition for the gap in the service. The selected limit is a sensitivity parameter and cannot change the underlying forecast. Range controls filter by calendar date. Include dates, units, method and input assumptions in downloads.

## Integration gates

At the halfway point, regenerate the analysis, replay real data through the service, verify hand-computed cases and invalid requests, and run the combined suite. Only then begin the interface. Before release, test themes, keyboard operation, mobile layout, filters, charts, endpoints and exports. Reproduce the build from a clean checkout. Keep raw files, secrets, environments and dependency trees out of Git.
