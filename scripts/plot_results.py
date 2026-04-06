##Plots all the modes' perplexity curves on one graph for easy comparison.
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot benchmark CSV results for multiple modes on one graph."
    )
    parser.add_argument(
        "--outputs_dir",
        type=Path,
        default=Path("outputs/Qwen_Qwen2.5-0.5B-Instruct__attention_sinks.csv"),
        help="Directory containing benchmark CSV files.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="Qwen_Qwen2.5-0.5B-Instruct__*.csv",
        help="Glob pattern to match CSV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/perplexity_all_modes.png"),
        help="Path to save the combined plot image.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="running_perplexity",
        help="Metric column to plot against step.",
    )
    return parser.parse_args()


def extract_mode_name(csv_path: Path) -> str:
    stem = csv_path.stem
    if "__" in stem:
        return stem.split("__")[-1]
    return stem


def main():
    args = parse_args()

    if not args.outputs_dir.exists():
        raise FileNotFoundError(f"Outputs directory not found: {args.outputs_dir}")

    csv_files = sorted(args.outputs_dir.glob(args.pattern))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {args.outputs_dir} matching pattern: {args.pattern}"
        )

    print("\nCSV files found:")
    for f in csv_files:
        print(f"  - {f}")

    plt.figure(figsize=(12, 7))

    markers = ["o", "s", "^", "D", "x", "*"]
    linestyles = ["-", "--", "-.", ":"]

    plotted_any = False

    for i, csv_file in enumerate(csv_files):
        df = pd.read_csv(csv_file)

        if "step" not in df.columns or args.metric not in df.columns:
            print(
                f"Skipping {csv_file.name}: required columns not found. "
                f"Found columns: {list(df.columns)}"
            )
            continue

        mode_name = extract_mode_name(csv_file)

        print(f"\nMode: {mode_name}")
        print(df[["step", args.metric]].head())
        print(df[["step", args.metric]].tail())

        plt.plot(
            df["step"],
            df[args.metric],
            marker=markers[i % len(markers)],
            linestyle=linestyles[i % len(linestyles)],
            linewidth=2,
            markersize=4,
            label=mode_name,
            alpha=0.9,
        )

        plotted_any = True

    if not plotted_any:
        raise ValueError("No valid CSVs were plotted.")

    plt.xlabel("Step")
    plt.ylabel(args.metric.replace("_", " ").title())
    plt.title(f"Perplexity vs Step ({args.metric.replace('_', ' ').title()})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=200)
    plt.show()


if __name__ == "__main__":
    main()