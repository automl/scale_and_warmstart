from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns

from matplotlib import pyplot as plt
from saws.tblog_utils import create_res_recursive

DEFAULT_MARKER_STYLE = {
    "markersize": 6,
    "markerfacecolor": 'white',
    "markeredgewidth": 1.5,
    "markeredgecolor": 'black',
}


def learning_curve_outlier_removal_iqr(y_values: np.ndarray) -> tuple[float, float]:
    """
    Uses an adjusted interquartile range (IQR) rule to remove outliers from the y-axis.
    """
    Q1 = np.percentile(y_values, 25)
    Q3 = np.percentile(y_values, 75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 0.8 * IQR
    upper_bound = Q3 + 2.5 * IQR

    return lower_bound, upper_bound


def plot_results(results_dirs: list[Path | str],
                 run_names: list[str],
                 output_dir: Path | str,
                 styles: list[dict],
                 x_axis: str = "flops",
                 metric: str = "Validation Loss",
                 smoothing=True,
                 smoothing_window: int = 20,
                 use_first_stage_warmstarting: bool = False,
                 remove_x_labels: bool = False,
                 remove_y_labels: bool = False,
                 remove_legend: bool = False,
                 ) -> None:
    """
    Plots the results for the given result directories with matching run_names.
    """
    results_dirs = [Path(results_dir) for results_dir in results_dirs]
    output_dir = Path(output_dir)
    sns.set_context("talk")
    fig, ax = plt.subplots()
    y_values = np.array([])  # used to determine y-axis limits

    for run_name, results_dir, style in zip(run_names, results_dirs, styles):
        parquet_file = results_dir / "tb_logs.parquet"
        if parquet_file.exists():
            data = pd.read_parquet(parquet_file, columns=[x_axis, metric, 'warmstart_stage'])
        else:
            data = create_res_recursive(results_dir)[[x_axis, metric, 'warmstart_stage']]
        data.dropna(inplace=True, axis=0)

        if not use_first_stage_warmstarting and data['warmstart_stage'].max() > 1:
            removed_data = data[data['warmstart_stage'] == 1]
            data = data[data['warmstart_stage'] > 1]
            data[x_axis] -= removed_data[x_axis].max()
        data.drop(columns=['warmstart_stage'], inplace=True)

        if smoothing:
            bins = len(data) // smoothing_window
            data['x_bin'] = pd.cut(data[x_axis], bins=bins)
            data = data.groupby('x_bin', observed=False).agg({x_axis: 'mean', metric: 'mean'}).reset_index(drop=True)

        markevery = np.linspace(0, len(data) - 1, num=20, dtype=int)

        sns.lineplot(data=data, x=x_axis, y=metric, ax=ax, label=run_name, **style,
                     markevery=markevery)
        y_values = np.concatenate([y_values, data[metric].values])
    if remove_x_labels:
        ax.set_xlabel("")
    if remove_y_labels:
        ax.set_ylabel("")
    else:
        ax.set_ylabel(f"{metric} smoothed" if smoothing else metric)
    if remove_legend:
        ax.get_legend().remove()
    ax.set_ylim(learning_curve_outlier_removal_iqr(y_values))
    plt.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{metric}_{x_axis}.png")
    fig.savefig(output_dir / f"{metric}_{x_axis}.pdf")
    plt.show()
    plt.close(fig)


def plot_all_results(
        results_dirs: list[Path | str],
        run_names: list[str],
        output_dir: Path | str,
        x_axes: str = "flops",
        metrics: list[str] = "Validation Loss",
        smoothing=True,
        smoothing_window: int = 20,
        use_first_stage_warmstarting: bool = False,
        recompute_results: bool = False,
        colors: list[str] | None = None,
        markers: list[str] | None = None,
        linestyle: list[str] | None = None,
        remove_x_labels: bool = False,
        remove_y_labels: bool = False,
        remove_legend: bool = False,
) -> None:
    """
    Plots all variations of axes and metrics for the results for the given result directories.
    The run_name at each index of run_names should match the results_dir at the same index in results_dirs.
    """
    if recompute_results:
        for result_dir in results_dirs:
            create_res_recursive(result_dir, recompute_results=recompute_results)

    styles = []
    for i in range(len(run_names)):
        style = {}
        if colors is not None:
            style["color"] = colors[i]
        else:
            style["color"] = sns.color_palette("deep")[i % 10]
        if markers is not None:
            # extend style dictionary with marker style
            style.update(DEFAULT_MARKER_STYLE)
            style["marker"] = markers[i]
            style["markeredgecolor"] = style["color"]
        if linestyle is not None:
            style["linestyle"] = linestyle[i]
        styles.append(style)

    for metric in metrics:
        for x_axis in x_axes:
            plot_results(
                results_dirs,
                run_names,
                output_dir,
                styles,
                x_axis=x_axis,
                metric=metric,
                smoothing=smoothing,
                smoothing_window=smoothing_window,
                use_first_stage_warmstarting=use_first_stage_warmstarting,
                remove_x_labels=remove_x_labels,
                remove_y_labels=remove_y_labels,
                remove_legend=remove_legend,
            )


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dirs",
                        type=str, required=True,
                        nargs='+',
                        help="Provide a list of directories containing the results. The order should match the run_names.")
    parser.add_argument("--run_names",
                        type=str,
                        required=True,
                        nargs='+',
                        help="Provide a list of names for each run. The order should match the results_dirs.")
    parser.add_argument("--colors",
                        type=str,
                        nargs='+',
                        default=None,
                        help="Provide a list of colors for each run. The order should match the results_dirs.")
    parser.add_argument("--markers",
                        type=str,
                        nargs='+',
                        default=None,
                        help="Provide a list of markers for each run. The order should match the results_dirs.")
    parser.add_argument("--linestyle",
                        type=str,
                        nargs='+',
                        default=None,
                        help="Provide a list of markers for each run. The order should match the results_dirs.")
    parser.add_argument("--output_dir",
                        type=str,
                        required=True,
                        help="Output directory where the figures will be saved.")
    parser.add_argument("--metrics",
                        type=str,
                        default=["Train Loss", "Validation Loss"],
                        nargs='+',
                        choices=["Train Loss", "Validation Loss"],
                        help="The list of y-axis metrics that will be plotted.")
    parser.add_argument("--x_axes",
                        type=str,
                        default=["step", "wall_time", "flops"],
                        nargs='+',
                        choices=["step", "wall_time", "flops", "tokens"],
                        help="The list of x-axes that will be plotted.")
    parser.add_argument("--smoothing",
                        action=argparse.BooleanOptionalAction,
                        help="Whether smoothing will be applied to the metric on the y-axis.")
    parser.add_argument("--smoothing_window",
                        type=int,
                        default=20,
                        help="The window size for the smoothing.")
    parser.add_argument("--use_first_stage_warmstarting",
                        action="store_true",
                        help="Recomputes the saved parquet files.")
    parser.add_argument("--recompute_results",
                        action="store_true",
                        help="Recomputes the saved parquet files.")
    parser.add_argument("--remove_x_labels",
                        action="store_true",
                        help="Removes the x-axis.")
    parser.add_argument("--remove_y_labels",
                        action="store_true",
                        help="Removes the y-axis.")
    parser.add_argument("--remove_legend",
                        action="store_true",
                        help="Removes the legend.")
    args = parser.parse_args()

    assert len(args.results_dirs) == len(args.run_names), \
        "The number of results_dirs should match the number of run_names."
    assert args.colors is None or len(args.colors) == len(args.run_names), \
        "The number of colors should match the number of run_names."
    assert args.markers is None or len(args.markers) == len(args.run_names), \
        "The number of markers should match the number of run_names."
    assert args.linestyle is None or len(args.linestyle) == len(args.run_names), \
        "The number of linestyles should match the number of run_names."

    return args


if __name__ == "__main__":
    args = get_args()
    plot_all_results(
        args.results_dirs,
        args.run_names,
        args.output_dir,
        x_axes=args.x_axes,
        metrics=args.metrics,
        smoothing=args.smoothing,
        smoothing_window=args.smoothing_window,
        use_first_stage_warmstarting=args.use_first_stage_warmstarting,
        recompute_results=args.recompute_results,
        colors=args.colors,
        markers=args.markers,
        linestyle=args.linestyle,
        remove_x_labels=args.remove_x_labels,
        remove_y_labels=args.remove_y_labels,
        remove_legend=args.remove_legend,
    )
