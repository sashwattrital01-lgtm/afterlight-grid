import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def moving_block_bootstrap(
    df: pd.DataFrame, block_size: int, n_replicates: int = 2000, seed: int = 42
) -> np.ndarray:
    """Perform moving-block bootstrap and compute diff (baseline MAE - model MAE).

    Uses deterministic seeds and blocks based on adjacent observed rows.
    """
    n = len(df)
    if n < block_size:
        return np.array([])

    actual = df["actual_mw"].values
    p50 = df["p50_mw"].values
    baseline = df["baseline_mw"].values

    rng = np.random.default_rng(seed)
    indices = np.arange(n - block_size + 1)
    results = []

    for _ in range(n_replicates):
        num_blocks = int(np.ceil(n / block_size))
        start_indices = rng.choice(indices, size=num_blocks)
        resampled_indices = np.concatenate(
            [np.arange(idx, idx + block_size) for idx in start_indices]
        )[:n]

        b_actual = actual[resampled_indices]
        b_p50 = p50[resampled_indices]
        b_baseline = baseline[resampled_indices]

        mae_model = np.mean(np.abs(b_actual - b_p50))
        mae_baseline = np.mean(np.abs(b_actual - b_baseline))
        results.append(mae_baseline - mae_model)

    return np.array(results)


def compute_metrics(
    actual: np.ndarray, pred: np.ndarray, baseline: np.ndarray, p10: np.ndarray, p90: np.ndarray
) -> dict:
    """Compute MAE, coverage, and upper-miss rates."""
    mae_model = np.mean(np.abs(actual - pred))
    mae_baseline = np.mean(np.abs(actual - baseline))
    coverage = np.mean((actual >= p10) & (actual <= p90))
    upper_miss = np.mean(actual > p90)

    return {
        "mae_model": mae_model,
        "mae_baseline": mae_baseline,
        "diff": mae_baseline - mae_model,
        "coverage": coverage,
        "upper_miss": upper_miss,
    }


def _season(month: int) -> str:
    if month in [12, 1, 2]:
        return "Winter"
    if month in [3, 4, 5]:
        return "Spring"
    if month in [6, 7, 8]:
        return "Summer"
    return "Fall"


def analyze_split(sdf: pd.DataFrame, n_replicates: int = 2000) -> dict:
    """Analyze a single backtest split including seasonal counts, coverage, upper-miss, and bootstrap intervals."""
    m = compute_metrics(
        sdf["actual_mw"].values,
        sdf["p50_mw"].values,
        sdf["baseline_mw"].values,
        sdf["p10_mw"].values,
        sdf["p90_mw"].values,
    )

    sdf = sdf.copy()
    sdf["season"] = sdf["date"].dt.month.apply(_season)

    seasonal_stats = []
    for season, group in sdf.groupby("season"):
        s = compute_metrics(
            group["actual_mw"].values,
            group["p50_mw"].values,
            group["baseline_mw"].values,
            group["p10_mw"].values,
            group["p90_mw"].values,
        )
        seasonal_stats.append(
            {
                "season": season,
                "count": len(group),
                "coverage": s["coverage"],
                "upper_miss": s["upper_miss"],
            }
        )

    boot_7 = moving_block_bootstrap(sdf, block_size=7, n_replicates=n_replicates)
    boot_28 = moving_block_bootstrap(sdf, block_size=28, n_replicates=n_replicates)

    def summarize_boot(arr):
        if len(arr) == 0:
            return None
        return {
            "q05": np.percentile(arr, 5),
            "q50": np.percentile(arr, 50),
            "q95": np.percentile(arr, 95),
        }

    return {
        "n": len(sdf),
        "metrics": m,
        "seasonal": seasonal_stats,
        "boot_7": summarize_boot(boot_7),
        "boot_28": summarize_boot(boot_28),
    }


def detect_gaps(df: pd.DataFrame) -> tuple[list, pd.DataFrame]:
    """Identify missing dates and explicitly note the gaps that would block calendar contiguity."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    full_range = pd.date_range(start=df["date"].min(), end=df["date"].max(), freq="D")
    missing = full_range.difference(df["date"])
    return [d.strftime("%Y-%m-%d") for d in missing], df


def main() -> None:
    parser = argparse.ArgumentParser(description="Afterlight Uncertainty Audit CLI")
    parser.add_argument(
        "--input",
        type=str,
        default="data/backtest.csv",
        help="Path to backtest.csv",
    )
    parser.add_argument(
        "--output", type=str, default="docs/uncertainty.md", help="Output Markdown path"
    )
    parser.add_argument(
        "--replicates", type=int, default=2000, help="Number of bootstrap replicates"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: {input_path} not found.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(input_path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    output_lines = ["# Afterlight Uncertainty Audit", ""]
    output_lines.append(f"Source: `{args.input}`")
    output_lines.append("")

    splits = sorted(df["split"].dropna().unique())
    for split in splits:
        sdf = df[df["split"] == split].copy().sort_values("date")
        result = analyze_split(sdf, n_replicates=args.replicates)

        output_lines.append(f"## Split: {split.capitalize()} (n={result['n']})")
        output_lines.append("")
        output_lines.append(f"- **Model MAE:** {result['metrics']['mae_model']:.2f} MW")
        output_lines.append(f"- **Baseline MAE:** {result['metrics']['mae_baseline']:.2f} MW")
        output_lines.append(
            f"- **MAE Improvement (Baseline - Model):** {result['metrics']['diff']:.2f} MW"
        )
        output_lines.append(f"- **80% Interval Coverage:** {result['metrics']['coverage']:.2%}")
        output_lines.append(
            f"- **Upper Miss Rate (Actual > P90):** {result['metrics']['upper_miss']:.2%}"
        )
        output_lines.append("")

        output_lines.append("### Paired-Difference Uncertainty (Baseline MAE - Model MAE)")
        output_lines.append(
            f"Computed via {args.replicates} deterministic moving-block bootstrap replicates."
        )
        output_lines.append("")
        output_lines.append("| Block Size | 5th Pct | Median | 95th Pct |")
        output_lines.append("|------------|---------|--------|----------|")

        for label, b in [("7 rows", result["boot_7"]), ("28 rows", result["boot_28"])]:
            if b:
                output_lines.append(
                    f"| {label} | {b['q05']:.2f} | {b['q50']:.2f} | {b['q95']:.2f} |"
                )
            else:
                output_lines.append(f"| {label} | N/A | N/A | N/A |")

        output_lines.append("")
        output_lines.append("### Seasonal Performance")
        output_lines.append("")
        output_lines.append("| Season | Count | Coverage | Upper Miss |")
        output_lines.append("|--------|-------|----------|------------|")
        for row in result["seasonal"]:
            output_lines.append(
                f"| {row['season']} | {row['count']} | {row['coverage']:.1%} | {row['upper_miss']:.1%} |"
            )

        output_lines.append("")

    missing_dates, _df_full = detect_gaps(df)
    output_lines.append("## Data Integrity and Gaps")
    output_lines.append("")
    output_lines.append("### Missing Dates in Backtest")
    if missing_dates:
        output_lines.append(f"Total missing: {len(missing_dates)}")
        for d in missing_dates:
            output_lines.append(f"- {d}")
    else:
        output_lines.append("No date gaps found in backtest.")

    output_lines.append("")
    output_lines.append("### Bootstrap Block Notes")
    output_lines.append("- Row blocks represent **adjacent observed rows** in the backtest CSV.")
    output_lines.append(
        "- Explicitly note that any date gaps in the series result in **non-contiguous calendar blocks**; the bootstrap treats these as observed adjacent rows."
    )
    output_lines.append(
        "- Moving block size is 7 or 28 observed rows, not calendar days, to respect contiguous observations."
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(output_lines))

    print(f"Audit complete. Results written to {output_path}")


if __name__ == "__main__":
    main()
