import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate comparison plots and summary stats from benchmark CSVs."
    )
    parser.add_argument(
        "--outputs_dir",
        type=Path,
        default=Path("outputs"),
        help="Directory containing benchmark CSV files.",
    )
    parser.add_argument(
        "--model_prefix",
        type=str,
        default="Qwen_Qwen2.5-0.5B-Instruct",
        help="Filename prefix before __<mode>.csv",
    )
    parser.add_argument(
        "--report_dir",
        type=Path,
        default=Path("outputs/report"),
        help="Directory to save plots and summary files.",
    )
    parser.add_argument(
        "--smooth_window",
        type=int,
        default=25,
        help="Rolling window for smoothed perplexity plot.",
    )
    return parser.parse_args()


def load_mode_csvs(outputs_dir: Path, model_prefix: str):
    modes = ["attention_sinks", "transformers", "windowed"]
    data = {}

    for mode in modes:
        path = outputs_dir / f"{model_prefix}__{mode}.csv"
        if path.exists():
            df = pd.read_csv(path)
            required = {
                "step",
                "mode",
                "model",
                "nll",
                "running_perplexity",
                "latency_sec",
                "cache_len",
                "peak_gpu_mem_mb",
            }
            missing = required - set(df.columns)
            if missing:
                raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
            data[mode] = df.copy()
        else:
            print(f"[warning] Missing file: {path}")

    if not data:
        raise FileNotFoundError(
            f"No CSVs found in {outputs_dir} for prefix {model_prefix}"
        )

    return data


def compute_summary(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for mode, df in data.items():
        rows.append(
            {
                "mode": mode,
                "model": df["model"].iloc[0],
                "start_step": int(df["step"].min()),
                "end_step": int(df["step"].max()),
                "num_points": int(len(df)),
                "final_running_perplexity": float(df["running_perplexity"].iloc[-1]),
                "min_running_perplexity": float(df["running_perplexity"].min()),
                "max_running_perplexity": float(df["running_perplexity"].max()),
                "mean_latency_sec": float(df["latency_sec"].mean()),
                "median_latency_sec": float(df["latency_sec"].median()),
                "p95_latency_sec": float(df["latency_sec"].quantile(0.95)),
                "max_cache_len": int(df["cache_len"].max()),
                "final_cache_len": int(df["cache_len"].iloc[-1]),
                "max_peak_gpu_mem_mb": float(df["peak_gpu_mem_mb"].max()),
            }
        )

    summary = pd.DataFrame(rows)
    summary = summary.sort_values("mode").reset_index(drop=True)
    return summary


def save_plot(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metric(data: dict[str, pd.DataFrame], metric: str, ylabel: str, title: str, output_path: Path):
    fig = plt.figure(figsize=(12, 7))
    for mode, df in data.items():
        plt.plot(df["step"], df[metric], label=mode, linewidth=2)
    plt.xlabel("Step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    save_plot(fig, output_path)


def plot_smoothed_perplexity(data: dict[str, pd.DataFrame], smooth_window: int, output_path: Path):
    fig = plt.figure(figsize=(12, 7))
    for mode, df in data.items():
        smoothed = df["running_perplexity"].rolling(window=smooth_window, min_periods=1).mean()
        plt.plot(df["step"], smoothed, label=f"{mode} (smoothed)", linewidth=2)
    plt.xlabel("Step")
    plt.ylabel("Running Perplexity")
    plt.title(f"Smoothed Running Perplexity (window={smooth_window})")
    plt.grid(True)
    plt.legend()
    save_plot(fig, output_path)


def plot_summary_bars(summary: pd.DataFrame, column: str, ylabel: str, title: str, output_path: Path):
    fig = plt.figure(figsize=(10, 6))
    plt.bar(summary["mode"], summary[column])
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, axis="y")
    save_plot(fig, output_path)


def write_markdown_summary(summary: pd.DataFrame, output_path: Path):
    lines = [
        "# Benchmark Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Quick read",
        "",
    ]

    if "transformers" in set(summary["mode"]):
        baseline = summary.loc[summary["mode"] == "transformers"].iloc[0]
        lines.append(
            f"- Transformers final running perplexity: {baseline['final_running_perplexity']:.4f}"
        )

    if "attention_sinks" in set(summary["mode"]):
        sinks = summary.loc[summary["mode"] == "attention_sinks"].iloc[0]
        lines.append(
            f"- Attention sinks final running perplexity: {sinks['final_running_perplexity']:.4f}"
        )

    if "windowed" in set(summary["mode"]):
        windowed = summary.loc[summary["mode"] == "windowed"].iloc[0]
        lines.append(
            f"- Windowed final running perplexity: {windowed['final_running_perplexity']:.4f}"
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    args.report_dir.mkdir(parents=True, exist_ok=True)

    data = load_mode_csvs(args.outputs_dir, args.model_prefix)
    summary = compute_summary(data)

    summary_csv = args.report_dir / "summary_stats.csv"
    summary_md = args.report_dir / "summary_stats.md"
    summary.to_csv(summary_csv, index=False)
    write_markdown_summary(summary, summary_md)

    plot_metric(
        data,
        metric="running_perplexity",
        ylabel="Running Perplexity",
        title="Perplexity vs Step",
        output_path=args.report_dir / "perplexity_comparison.png",
    )

    plot_smoothed_perplexity(
        data,
        smooth_window=args.smooth_window,
        output_path=args.report_dir / "perplexity_smoothed.png",
    )

    plot_metric(
        data,
        metric="latency_sec",
        ylabel="Latency (sec)",
        title="Latency vs Step",
        output_path=args.report_dir / "latency_comparison.png",
    )

    plot_metric(
        data,
        metric="cache_len",
        ylabel="Cache Length",
        title="Cache Length vs Step",
        output_path=args.report_dir / "cache_len_comparison.png",
    )

    plot_metric(
        data,
        metric="peak_gpu_mem_mb",
        ylabel="Peak GPU Memory (MB)",
        title="Peak GPU Memory vs Step",
        output_path=args.report_dir / "peak_gpu_mem_comparison.png",
    )

    plot_summary_bars(
        summary,
        column="final_running_perplexity",
        ylabel="Final Running Perplexity",
        title="Final Running Perplexity by Mode",
        output_path=args.report_dir / "final_perplexity_bar.png",
    )

    plot_summary_bars(
        summary,
        column="mean_latency_sec",
        ylabel="Mean Latency (sec)",
        title="Mean Latency by Mode",
        output_path=args.report_dir / "mean_latency_bar.png",
    )

    plot_summary_bars(
        summary,
        column="max_cache_len",
        ylabel="Max Cache Length",
        title="Max Cache Length by Mode",
        output_path=args.report_dir / "max_cache_len_bar.png",
    )

    print("Saved report files to:")
    print(f"  - {summary_csv}")
    print(f"  - {summary_md}")
    for name in [
        "perplexity_comparison.png",
        "perplexity_smoothed.png",
        "latency_comparison.png",
        "cache_len_comparison.png",
        "peak_gpu_mem_comparison.png",
        "final_perplexity_bar.png",
        "mean_latency_bar.png",
        "max_cache_len_bar.png",
    ]:
        print(f"  - {args.report_dir / name}")


if __name__ == "__main__":
    main()
