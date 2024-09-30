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

reds_palette = sns.color_palette("Reds", 11)
blues_palette = sns.color_palette("Blues", 11)

COLOR_DICT = {
    "[0-2] WS": sns.color_palette("Reds")[2],
    "[0-4] WS": sns.color_palette("Reds")[3],
    "[0-6] WS": sns.color_palette("Reds")[4],
    "[0-8] WS": sns.color_palette("Reds")[5],
    "[0-2] muP": sns.color_palette("Blues")[2],
    "[0-4] muP": sns.color_palette("Blues")[3],
    "[0-6] muP": sns.color_palette("Blues")[4],
    "[0-8] muP": sns.color_palette("Blues")[5],
    "[2-4] WS": sns.color_palette("OrRd")[3],
    "[2-6] WS": sns.color_palette("OrRd")[4],
    "[2-8] WS": sns.color_palette("OrRd")[5],
    "[2-4] muP": sns.color_palette("Greens")[3],
    "[2-6] muP": sns.color_palette("Greens")[4],
    "[2-8] muP": sns.color_palette("Greens")[5],
    "[4-6] WS": sns.color_palette("Oranges")[4],
    "[4-8] WS": sns.color_palette("Oranges")[5],
    "[4-6] muP": sns.color_palette("Purples")[4],
    "[4-8] muP": sns.color_palette("Purples")[5],
    "muP": sns.color_palette("Greys")[5],
    "zeros": sns.color_palette("Accent")[0],
    "zeros_with_mup": sns.color_palette("Accent")[1],
    "zeros_with_shrinking": sns.color_palette("Accent")[5],
    "zeros_with_perturbation": sns.color_palette("Accent")[2],
    "snp_zeros_with_mup": sns.color_palette("Accent")[4],
    "shrink_0.0": reds_palette[0],
    "shrink_0.1": reds_palette[1],
    "shrink_0.2": reds_palette[2],
    "shrink_0.3": reds_palette[3],
    "shrink_0.4": reds_palette[4],
    "shrink_0.5": reds_palette[5],
    "shrink_0.6": reds_palette[6],
    "shrink_0.7": reds_palette[7],
    "shrink_0.8": reds_palette[8],
    "shrink_0.9": reds_palette[9],
    "shrink_1.0": reds_palette[10],
    "perturb_0.0": blues_palette[0],
    "perturb_0.1": blues_palette[1],
    "perturb_0.2": blues_palette[2],
    "perturb_0.3": blues_palette[3],
    "perturb_0.4": blues_palette[4],
    "perturb_0.5": blues_palette[5],
    "perturb_0.6": blues_palette[6],
    "perturb_0.7": blues_palette[7],
    "perturb_0.8": blues_palette[8],
    "perturb_0.9": blues_palette[9],
    "perturb_1.0": blues_palette[10],

}

NAMES_DICT = {
    "[0-2] WS": "WS",
    "[0-2] muP": "muP",
    "[0-4] WS": "WS",
    "[0-4] muP": "muP",
    "[0-6] WS": "WS",
    "[0-6] muP": "muP",
    "[0-8] WS": "WS",
    "[0-8] muP": "muP",
    "[2-4] WS": "WS",
    "[2-4] muP": "muP",
    "[4-6] WS": "WS",
    "[4-6] muP": "muP",
    "muP": "muP",
    "zeros": "zeros",
    "zeros_with_mup": "zeros + muP",
    "zeros_with_shrinking": "zeros + shrink",
    "zeros_with_perturbation": "zeros + perturb",
    "snp_zeros_with_mup": "snp + muP",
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


def smooth_data(data: pd.DataFrame, smoothing_window: int, metric: str) -> pd.DataFrame:
    """
    Smooths the data using a rolling window and gaussian smoothing.
    """
    for warmstart_stage in data['warmstart_stage'].unique():
        current_stage = data[data['warmstart_stage'] == warmstart_stage].copy()
        current_stage = current_stage.interpolate().bfill().ffill()
        # current_stage.loc[:, metric] = current_stage[metric].rolling(smoothing_window, min_periods=1).mean()
        current_stage.loc[:, metric] = current_stage[metric].rolling(smoothing_window, win_type='gaussian', min_periods=1).mean(std=smoothing_window/10)
        # current_stage.loc[:, metric] = current_stage[metric].ewm(alpha=0.01).mean()
        data.loc[data['warmstart_stage'] == warmstart_stage] = current_stage
    return data


def plot_results(
        ax: plt.Axes,
        results_dirs: list[Path | str],
        run_names: list[str],
        styles: list[dict],
        x_axis: str = "flops",
        metric: str = "Validation Loss",
        smoothing=True,
        smoothing_window: int = 20,
        use_first_stage_warmstarting: bool = False,
        remove_x_labels: bool = False,
        remove_y_labels: bool = False,
        remove_legend: bool = False,
        x_limits: tuple[float, float] | None = None,
        y_limits: tuple[float, float] | None = None,
        y_scale: str = "linear",
        x_scale: str = "linear",
        subtitle: str | None = None,
) -> None:
    """
    Plots the results for the given result directories with matching run_names.
    """
    results_dirs = [Path(results_dir) for results_dir in results_dirs]

    y_values = np.array([])  # used to determine y-axis limits

    for run_name, results_dir, style in zip(run_names, results_dirs, styles):
        if (results_dir / "result.yaml").exists():
            parquet_file = results_dir / "tb_logs.parquet"
            if parquet_file.exists():
                data = pd.read_parquet(parquet_file, columns=[x_axis, metric, 'warmstart_stage'])
            else:
                data = create_res_recursive(results_dir)[[x_axis, metric, 'warmstart_stage']]
            if smoothing:
                data = smooth_data(data, smoothing_window, metric)

            if not use_first_stage_warmstarting and data['warmstart_stage'].max() > 1:
                removed_data = data[data['warmstart_stage'] == 1]
                data = data[data['warmstart_stage'] > 1]
                data[x_axis] -= removed_data[x_axis].max()

            data.drop(columns=['warmstart_stage'], inplace=True)
        else:
            data = []
            for sub_dir in results_dir.iterdir():
                if sub_dir.is_dir() and sub_dir.name.startswith("seed="):
                    parquet_file = sub_dir / "tb_logs.parquet"
                    if parquet_file.exists():
                        data_seed = pd.read_parquet(parquet_file, columns=[x_axis, metric, 'warmstart_stage'])
                    else:
                        data_seed = create_res_recursive(results_dir.sub_dir)[[x_axis, metric, 'warmstart_stage']]

                    if smoothing:
                        data_seed = smooth_data(data_seed, smoothing_window, metric)

                    data.append(data_seed)
            assert set([len(data_seed) for data_seed in data]) == 1, \
                "Runs from different seeds should have the same length."

            if not use_first_stage_warmstarting and data['warmstart_stage'].max() > 1:
                removed_data = data[data['warmstart_stage'] == 1]
                data = data[data['warmstart_stage'] > 1]
                data[x_axis] -= removed_data[x_axis].max()
            data.drop(columns=['warmstart_stage'], inplace=True)
            data = pd.concat(data)

        data.replace([np.inf, -np.inf], np.nan, inplace=True)
        data.dropna(inplace=True, axis=0)

        if 'marker' in style:
            style["markevery"] = np.linspace(0, len(data) - 1, num=20, dtype=int)
        # print(data)
        if run_name in COLOR_DICT:
            style["color"] = COLOR_DICT[run_name]
        if run_name in NAMES_DICT:
            run_name = NAMES_DICT[run_name]
        sns.lineplot(data=data, x=x_axis, y=metric, ax=ax, label=run_name, errorbar='se', **style)

        y_values = np.concatenate([y_values, data[metric].values])
    if remove_x_labels:
        ax.set_xlabel("")
    if remove_y_labels:
        ax.set_ylabel("")
    else:
        ax.set_ylabel(metric)
    if remove_legend:
        ax.get_legend().remove()
    if x_limits is not None:
        ax.set_xlim(x_limits)
    if y_limits is not None:
        ax.set_ylim(y_limits)
    if subtitle is not None:
        ax.set_title(subtitle)
    ax.set_yscale(y_scale)
    ax.set_xscale(x_scale)
    # ax.set_ylim(learning_curve_outlier_removal_iqr(y_values))


def get_styles(run_names: list[str], colors: list[str] | None = None, markers: list[str] | None = None,
               linestyle: list[str] | None = None) -> list[dict]:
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
    return styles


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
        x_limits: tuple[float, float] | None = None,
        y_limits: tuple[float, float] | None = None,
        y_scale: str = "linear",
        x_scale: str = "linear",
        subtitle: str | None = None,
        filename: str | None = None,
) -> None:
    """
    Plots all variations of axes and metrics for the results for the given result directories.
    The run_name at each index of run_names should match the results_dir at the same index in results_dirs.
    """
    if recompute_results:
        for result_dir in results_dirs:
            create_res_recursive(result_dir, recompute_results=recompute_results)

    if filename is not None and (len(metrics) > 1 or len(x_axes) > 1):
        raise ValueError("Filename can only be provided when plotting a single metric and x-axis.")

    styles = get_styles(run_names, colors=colors, markers=markers, linestyle=linestyle)
    for metric in metrics:
        for x_axis in x_axes:
            output_dir = Path(output_dir)
            sns.set_context("talk")
            fig, ax = plt.subplots()

            plot_results(
                ax,
                results_dirs,
                run_names,
                styles,
                x_axis=x_axis,
                metric=metric,
                smoothing=smoothing,
                smoothing_window=smoothing_window,
                use_first_stage_warmstarting=use_first_stage_warmstarting,
                remove_x_labels=remove_x_labels,
                remove_y_labels=remove_y_labels,
                remove_legend=remove_legend,
                x_limits=x_limits,
                y_limits=y_limits,
                y_scale=y_scale,
                x_scale=x_scale,
                subtitle=subtitle,
            )
            plt.tight_layout()

            output_dir.mkdir(parents=True, exist_ok=True)
            current_filename = filename if filename is not None else f"{metric}_{x_axis}"
            fig.savefig(output_dir / f"{current_filename}.png")
            fig.savefig(output_dir / f"{current_filename}.pdf")
            plt.show()
            plt.close(fig)
            print(f"Plots saved to {output_dir} with filenames {filename}.")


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
                        default=["Validation Loss"],
                        nargs='+',
                        choices=["Train Loss", "Validation Loss"],
                        help="The list of y-axis metrics that will be plotted.")
    parser.add_argument("--x_axes",
                        type=str,
                        default=["tokens", "flops"],
                        nargs='+',
                        choices=["step", "flops", "tokens"],
                        help="The list of x-axes that will be plotted.")
    parser.add_argument("--smoothing",
                        action=argparse.BooleanOptionalAction,
                        help="Whether smoothing will be applied to the metric on the y-axis.")
    parser.add_argument("--smoothing_window",
                        type=int,
                        default=500,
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
    parser.add_argument("--y_limits",
                        type=float,
                        nargs=2,
                        default=None,
                        help="The y-axis limits for the plot.")
    parser.add_argument("--x_limits",
                        type=float,
                        nargs=2,
                        default=None,
                        help="The x-axis limits for the plot.")
    parser.add_argument("--y_scale",
                        type=str,
                        default="linear",
                        choices=["linear", "log"],
                        help="The scale of the y-axis.")
    parser.add_argument("--x_scale",
                        type=str,
                        default="linear",
                        choices=["linear", "log"],
                        help="The scale of the x-axis.")
    parser.add_argument("--subtitle",
                        type=str,
                        default=None,
                        help="The subtitle of the plot.")
    parser.add_argument("--filename",
                        type=str,
                        default=None,
                        help="The filename for the plot.")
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
        y_limits=args.y_limits,
        x_limits=args.x_limits,
        y_scale=args.y_scale,
        x_scale=args.x_scale,
        subtitle=args.subtitle,
        filename=args.filename,
    )
