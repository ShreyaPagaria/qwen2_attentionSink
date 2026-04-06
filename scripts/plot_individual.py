# import argparse
# from pathlib import Path

# import pandas as pd
# import matplotlib.pyplot as plt


# def parse_args():
#     parser = argparse.ArgumentParser(description='Plot benchmark CSV results.')
#     parser.add_argument(
#         '--csv',
#         type=Path,
#         default=Path('outputs/Qwen_Qwen2.5-0.5B-Instruct__attention_sinks.csv'),
#         help='Path to the benchmark CSV file.',
#     )
#     parser.add_argument(
#         '--output',
#         type=Path,
#         default=Path('outputs/perplexity_plot_as.png'),
#         help='Path to save the plot image.',
#     )
#     parser.add_argument(
#         '--metric',
#         type=str,
#         default='running_perplexity',
#         help='Metric column to plot against step.',
#     )
#     return parser.parse_args()


# def main():
#     args = parse_args()
#     if not args.csv.exists():
#         raise FileNotFoundError(f'CSV file not found: {args.csv}')

#     df = pd.read_csv(args.csv)
#     if 'step' not in df.columns or args.metric not in df.columns:
#         raise ValueError(
#             f'CSV must contain "step" and "{args.metric}" columns. Found: {list(df.columns)}'
#         )

#     plt.figure(figsize=(10, 6))
#     plt.plot(df['step'], df[args.metric], marker='o', linestyle='-')
#     plt.xlabel('Step')
#     plt.ylabel(args.metric.replace('_', ' ').title())
#     plt.title(f"{args.csv.stem} — {args.metric.replace('_', ' ').title()}")
#     plt.grid(True)
#     plt.tight_layout()
#     args.output.parent.mkdir(parents=True, exist_ok=True)
#     plt.savefig(args.output)
#     plt.show()


# if __name__ == '__main__':
#     main()

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

base = Path("outputs")

files = {
    "attention_sinks": base / "Qwen_Qwen2.5-0.5B-Instruct__attention_sinks.csv",
    "transformers": base / "Qwen_Qwen2.5-0.5B-Instruct__transformers.csv",
    "windowed": base / "Qwen_Qwen2.5-0.5B-Instruct__windowed.csv",
}

plt.figure(figsize=(12, 7))

for label, path in files.items():
    df = pd.read_csv(path)
    plt.plot(df["step"], df["running_perplexity"], label=label, linewidth=2)

plt.xlabel("Step")
plt.ylabel("Running Perplexity")
plt.title("Perplexity vs Step (Qwen2 Benchmark)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(base / "comparison_plot.png", dpi=200)
plt.show()