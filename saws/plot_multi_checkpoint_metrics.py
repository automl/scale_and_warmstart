import argparse
import re

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
import yaml
import numpy as np
import matplotlib.ticker as mticker

X_AXIS = 'base model training steps'
MARKERS = ['o', 's', 'D', '^', 'v', 'P', 'X', 'p', 'h', 'd', 'H', '*', '8', '>', '<', '1', '2', '3', '4', 'x', '|', '_']

DEFAULT_MARKER_STYLE_SEABORN = {
    "markersize": 6,
    "markerfacecolor": 'white',
    "markeredgewidth": 1.5,
    "markeredgecolor": 'black',
}

MAXIMUM_MARKER_SIZE = 80
MINIMUM_MARKER_SIZE = 20
MARKER_TYPE = 'D'


def load_results(results_dirs: list[str | Path], target_training_percentages: list[float], run_names: list[str],
                 metrics: list[str], smoothing_window: int = 20) -> dict[str, pd.DataFrame]:
    results_dirs = [Path(results_dir) for results_dir in results_dirs]
    results = {}

    for run_name, results_dir, target_training_percentage in zip(run_names, results_dirs, target_training_percentages):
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

            result_df_row += list(data.iloc[(int(len(data) * target_training_percentage) - 1)])
            result_df_rows.append(result_df_row)
        result_df = pd.DataFrame(result_df_rows, columns=[X_AXIS] + metrics)
        results[run_name] = result_df.sort_values(X_AXIS)
    return results


def plot_checkpoint_metrics(results_dirs: list[str], target_training_percentages: list[float] | None,
                            run_names: list[str], metrics: list[str], output_dir: str,
                            smoothing_window: int, color_palette: str, add_markers: bool, normalize: bool,
                            percentage: bool) -> None:
    version = "v2"
    if target_training_percentages is None:
        target_training_percentages = [1.] * len(results_dirs)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(results_dirs, target_training_percentages, run_names, metrics, smoothing_window)

    if color_palette == "sequential":
        colors = sns.color_palette(plt.cm.magma(np.linspace(0.25, 0.75, len(run_names))))
    elif color_palette == "qualitative":
        colors = [sns.color_palette("deep")[i] for i in range(len(run_names))]
    else:
        raise ValueError(f"Color palette {color_palette} not supported.")

    sns.set_style("whitegrid")
    sns.set_context("talk")

    for metric in metrics:
        fig, ax = plt.subplots()
        for i, (run_name, color) in enumerate(zip(run_names, colors)):
            style = {}
            if add_markers or version == 'v2':
                style.update(DEFAULT_MARKER_STYLE_SEABORN)
                style["markeredgecolor"] = color
                style["markevery"] = 1
                if color_palette == "sequential":
                    style["marker"] = MARKER_TYPE
                elif color_palette == "qualitative":
                    style["marker"] = MARKERS[i]

            data = results[run_name]
            if normalize:
                data[metric] = (data[metric] - data[metric].min()) / (data[metric].max() - data[metric].min())
            if percentage:
                data[X_AXIS] = data[X_AXIS] / data[X_AXIS].max() * 100

            if version == 'v1':
                sns.lineplot(data=data, x=X_AXIS, y=metric, ax=ax, label=run_name, color=color, zorder=1, **style)
            elif version == 'v2':
                inverse_ranks = data[metric].rank(ascending=False)
                inverse_ranks = (inverse_ranks - inverse_ranks.min()) / (inverse_ranks.max() - inverse_ranks.min())
                marker_size = (MAXIMUM_MARKER_SIZE - 20) * inverse_ranks + 20
                colors = [color + (alpha,) for alpha in inverse_ranks]
                ax.scatter(data[X_AXIS], data[
                    metric], c=colors, edgecolors=color, marker=style["marker"],
                           linewidth=style["markeredgewidth"], zorder=1, label=run_name,
                           s=marker_size)  # style["markerfacecolor"]

                sns.lineplot(data=data, x=X_AXIS, y=metric, ax=ax, color='grey', zorder=0, linestyle=':',
                             marker=style["marker"], markersize=MAXIMUM_MARKER_SIZE // 10, markevery=1,
                             markerfacecolor='white', markeredgecolor='white')

            # Highlight the best point
            y_min = data[metric].min()
            x_min = data[data[metric] == y_min][X_AXIS].values[0]
            plt.scatter([x_min], [y_min], color=color, edgecolors='red', marker=style["marker"],
                        s=int(MAXIMUM_MARKER_SIZE * 1.2), linewidth=1.5, zorder=2)

        # if len(set(target_training_percentages)) > 1:
        #     legend = ax.legend()
        #     legend.set_title("target training \npercentages")
        if percentage:
            def to_percent(x, pos):
                return f'{x:.0f}%'
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(to_percent))

        ax.grid(axis='x', linestyle='')
        # ax.tick_params(axis='x', top=False, grid_color='none', reset=True)
        plt.tight_layout()
        plt.show()
        fig.savefig(output_dir / f"{metric}{'_percentage' if percentage else '_step'}.png")
        fig.savefig(output_dir / f"{metric}{'_percentage' if percentage else '_step'}.pdf")
        plt.close(fig)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dirs",
                        type=str, required=True,
                        nargs='+',
                        help=("The list of directories which will be plotted. Each directory must contain warmstarted "
                              "run directories whose names all end in with the step they were warmstarted from."))
    parser.add_argument("--target_training_percentages",
                        type=float,
                        nargs='+',
                        default=None,
                        help=("At which percantage of the target model training steps the metric should be looked at."
                              "This has to be specified for all results directories and values must be between 0 and 1."
                              "If no values are provided, it will be set to 1."))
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
                        default="sequential",
                        choices=["sequential", "qualitative"],
                        help="Chooses if the colors should be sequential or qualitative.")
    parser.add_argument("--add_markers",
                        action=argparse.BooleanOptionalAction,
                        help="Whether markers will be added at each base step.")
    parser.add_argument("--normalize",
                        action=argparse.BooleanOptionalAction,
                        help="Whether the y-axis should be normalized.")
    parser.add_argument("--percentage",
                        action=argparse.BooleanOptionalAction,
                        help="Whether the x-axis should be in percent.")
    args = parser.parse_args()
    assert len(args.run_names) == len(
        args.results_dirs), "The number of run names must match the number of results directories."
    if args.target_training_percentages is not None:
        assert len(args.target_training_percentages) == len(
            args.results_dirs), "The number of target training percentages must match the number of results directories."
        assert all(
            0 <= target_training_percentage <= 1 for target_training_percentage in args.target_training_percentages), \
            "The target training percentage must be between 0 and 1."
    return args


if __name__ == "__main__":
    args = get_args()
    plot_checkpoint_metrics(
        results_dirs=args.results_dirs,
        target_training_percentages=args.target_training_percentages,
        run_names=args.run_names,
        metrics=args.metrics,
        output_dir=args.output_dir,
        smoothing_window=args.smoothing_window,
        color_palette=args.color_palette,
        add_markers=args.add_markers,
        normalize=args.normalize,
        percentage=args.percentage,
    )
