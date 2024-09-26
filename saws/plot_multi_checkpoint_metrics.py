import argparse
import re

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
import yaml
import numpy as np

X_AXIS = 'base model training steps'
MARKERS = ['o', 's', 'D', '^', 'v', 'P', 'X', 'p', 'h', 'd', 'H', '*', '8', '>', '<', '1', '2', '3', '4', 'x', '|', '_']

DEFAULT_MARKER_STYLE = {
    "markersize": 6,
    "markerfacecolor": 'white',
    "markeredgewidth": 1.5,
    "markeredgecolor": 'black',
}

def load_results(results_dirs: list[str | Path], run_names: list[str], metrics: list[str],
                 smoothing_window: int = 20) -> dict[str, pd.DataFrame]:
    results_dirs = [Path(results_dir) for results_dir in results_dirs]
    results = {}
    for run_name, results_dir in zip(run_names, results_dirs):
        result_df_rows = []
        for run_dir in results_dir.iterdir():
            result_df_row = []
            if not run_dir.is_dir():
                continue
            # regex get the last numbers in the directory name
            match = re.search(r"\d+$", run_dir.name)
            if not match:
                continue
            step = int(match.group())
            result_df_row.append(step)

            parquet_file = run_dir / "tb_logs.parquet"
            if not parquet_file.exists():
                raise ValueError(f"Parquet file not found in {parquet_file}")
            data = pd.read_parquet(parquet_file, columns=metrics + ['warmstart_stage'])
            data = data[data['warmstart_stage'] == data['warmstart_stage'].max()].drop(columns=['warmstart_stage'])
            # fill up nan values
            data = data.interpolate().bfill().ffill().rolling(smoothing_window).mean()
            result_df_row += list(data.iloc[-1])  # Can be extended to other points during training
            result_df_rows.append(result_df_row)
        result_df = pd.DataFrame(result_df_rows, columns=[X_AXIS] + metrics)
        results[run_name] = result_df.sort_values(X_AXIS)
    return results


def plot_checkpoint_metrics(results_dirs: list[str], run_names: list[str], metrics: list[str], output_dir: str,
                            smoothing_window: int, color_palette: str, add_markers: bool) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(results_dirs, run_names, metrics, smoothing_window)

    if color_palette == "sequential":
        colors = sns.color_palette(plt.cm.magma(np.linspace(0.25, 0.75, len(run_names))))
    elif color_palette == "qualitative":
        colors = [sns.color_palette("deep")[i] for i in range(len(run_names))]
    else:
        raise ValueError(f"Color palette {color_palette} not supported.")

    sns.set_style("whitegrid")

    for metric in metrics:
        fig, ax = plt.subplots()
        for i, (run_name, color) in enumerate(zip(run_names, colors)):
            style = {}
            if add_markers:
                style.update(DEFAULT_MARKER_STYLE)
                style["markeredgecolor"] = style["color"]
                style["markevery"] = data[X_AXIS].values
                if color_palette == "sequential":
                    style["marker"] = "X"
                elif color_palette == "qualitative":
                    style["marker"] = MARKERS[i]

            data = results[run_name]
            sns.lineplot(data=data, x=X_AXIS, y=metric, ax=ax, label=run_name, color=color, **style)

        plt.tight_layout()
        fig.savefig(output_dir / f"{metric}.png")
        plt.close(fig)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dirs",
                        type=str, required=True,
                        nargs='+',
                        help=("The list of directories which will be plotted. Each directory must contain warmstarted "
                              "run directories whose names all end in with the step they were warmstarted from."))
    parser.add_argument("--run_names",
                        type=str, required=True,
                        nargs='+',
                        help="The names of the runs corresponding to the results directories.")
    parser.add_argument("--output_dir",
                        type=str,
                        required=True,
                        help="Output directory where the figures will be saved.")
    parser.add_argument("--metrics",
                        type=str,
                        nargs='+',
                        default=["Validation Loss"],
                        help="The list of y-axis metrics that will be plotted.")
    parser.add_argument("--smoothing_window",
                        type=int,
                        default=20,
                        help="The window size for the rolling mean smoothing.")
    parser.add_argument("--color_palette",
                        type=str,
                        required=True,
                        default="sequential",
                        choices=["sequential", "qualitative"],
                        help="Chooses if the colors should be sequential or qualitative.")
    parser.add_argument("--add_markers",
                        action=argparse.BooleanOptionalAction,
                        help="Whether markers will be added at each base step.")
    args = parser.parse_args()
    assert len(args.run_names) == len(
        args.results_dirs), "The number of run names must match the number of results directories."
    return args


if __name__ == "__main__":
    args = get_args()
    plot_checkpoint_metrics(
        results_dirs=args.results_dirs,
        run_names=args.run_names,
        metrics=args.metrics,
        output_dir=args.output_dir,
        smoothing_window=args.smoothing_window,
        color_palette=args.color_palette,
        add_markers=args.add_markers,
    )
