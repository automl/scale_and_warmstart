from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns

from matplotlib import pyplot as plt
from saws.tblog_utils import create_res_recursive
from saws.plot_utils import add_tail_highlight, dashed_rectangle

DEFAULT_MARKER_STYLE = {
    "markersize": 6,
    "markerfacecolor": 'white',
    "markeredgewidth": 1.5,
    "markeredgecolor": 'black',
}

reds_palette = sns.color_palette("Reds", 11)
blues_palette = sns.color_palette("Blues", 11)

MUP_COLOR = "black"
OUR_COLOR = "orange"
color_picker = lambda x: MUP_COLOR if "mup" in x.lower() else OUR_COLOR

COLOR_DICT = {
    "0-2 WS": color_picker("WS"),
    "0-4 WS": color_picker("WS"),
    "0-6 WS": color_picker("WS"),
    "0-8 WS": color_picker("WS"),
    "0-2 muP": color_picker("muP"),
    "0-4 muP": color_picker("muP"),
    "0-6 muP": color_picker("muP"),
    "0-8 muP": color_picker("muP"),
    "2-4 WS": color_picker("WS"),
    "2-6 WS": color_picker("WS"),
    "2-8 WS": color_picker("WS"),
    "2-10 WS": color_picker("WS"),
    "2-12 WS": color_picker("WS"),
    "2-4 muP": color_picker("muP"),
    "2-6 muP": color_picker("muP"),
    "2-8 muP": color_picker("muP"),
    "2-10 muP": color_picker("muP"),
    "2-12 muP": color_picker("muP"),
    "4-6 WS": color_picker("WS"),
    "4-8 WS": color_picker("WS"),
    "4-10 WS": color_picker("WS"),
    "4-12 WS": color_picker("WS"),
    "4-6 muP": color_picker("muP"),
    "4-8 muP": color_picker("muP"),
    "4-10 muP": color_picker("muP"),
    "4-12 muP": color_picker("muP"),
    "0-4-8 WS": blues_palette[10],
    "muP": color_picker("muP"),
    "zeros": sns.color_palette("Accent")[0],
    "zeros_with_mup": sns.color_palette("Accent")[1],
    "zeros_with_shrinking": sns.color_palette("Accent")[5],
    "zeros_with_perturbation": sns.color_palette("Accent")[2],
    "snp_zeros_with_mup": sns.color_palette("Accent")[4],
    "slice": sns.color_palette("Accent")[2],
    "slice_with_mup": sns.color_palette("Accent")[1],
    "snp_slice_with_mup": sns.color_palette("Accent")[4],
    "shrink_0.0": reds_palette[0],
    "shrink_0.1": reds_palette[1],
    "shrink_0.2": reds_palette[2],
    "shrink_0.3": reds_palette[3],
    "shrink_0.4": color_picker("muP"),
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
    "equal weighting": sns.color_palette("deep")[0],
    "50% every step": sns.color_palette("deep")[1],
    "100% every step": sns.color_palette("deep")[2],

}

MUP_PLOT_LABEL = r'$\mu$P'
OUR_NAME = "WS"
NAMES_DICT = {
    "0-2 WS": OUR_NAME,
    "0-2 muP": MUP_PLOT_LABEL,
    "0-4 WS": OUR_NAME,
    "0-4 muP": MUP_PLOT_LABEL,
    "0-6 WS": OUR_NAME,
    "0-6 muP": MUP_PLOT_LABEL,
    "0-8 WS": OUR_NAME,
    "0-8 muP": MUP_PLOT_LABEL,
    "2-4 WS": OUR_NAME,
    "2-4 muP": MUP_PLOT_LABEL,
    "2-6 WS": OUR_NAME,
    "2-6 muP": MUP_PLOT_LABEL,
    "2-8 WS": OUR_NAME,
    "2-8 muP": MUP_PLOT_LABEL,
    "2-10 WS": OUR_NAME,
    "2-10 muP": MUP_PLOT_LABEL,
    "2-12 WS": OUR_NAME,
    "2-12 muP": MUP_PLOT_LABEL,
    "4-6 WS": OUR_NAME,
    "4-6 muP": MUP_PLOT_LABEL,
    "4-8 WS": OUR_NAME,
    "4-8 muP": MUP_PLOT_LABEL,
    "4-10 WS": OUR_NAME,
    "4-10 muP": MUP_PLOT_LABEL,
    "4-12 WS": OUR_NAME,
    "4-12 muP": MUP_PLOT_LABEL,
    "0-4-8 WS": "Succ. " + OUR_NAME,
    "muP": MUP_PLOT_LABEL,
    "zeros": "zeros",
    "zeros_with_mup": f"zeros + {MUP_PLOT_LABEL}",
    "zeros_with_shrinking": "zeros + shrink",
    "zeros_with_perturbation": "zeros + perturb",
    "snp_zeros_with_mup": OUR_NAME,
    "slice": "slice",
    "slice_with_mup": f"slice + {MUP_PLOT_LABEL}",
    "snp_slice_with_mup": f"snp + slice + {MUP_PLOT_LABEL}",
    "0-2 WS slice_with_mup": f"slice + {MUP_PLOT_LABEL}",
    "0-4 WS slice_with_mup": f"slice + {MUP_PLOT_LABEL}",
    "0-6 WS slice_with_mup": f"slice + {MUP_PLOT_LABEL}",
    "0-8 WS slice_with_mup": f"slice + {MUP_PLOT_LABEL}",
    "0-2 WS slice": "slice",
    "0-4 WS slice": "slice",
    "0-6 WS slice": "slice",
    "0-8 WS slice": "slice",
    "0-2 WS snp_slice_with_mup": f"snp + slice + {MUP_PLOT_LABEL}",
    "0-4 WS snp_slice_with_mup": f"snp + slice + {MUP_PLOT_LABEL}",
    "0-6 WS snp_slice_with_mup": f"snp + slice + {MUP_PLOT_LABEL}",
    "0-8 WS snp_slice_with_mup": f"snp + slice + {MUP_PLOT_LABEL}",
    "2-4 WS slice_with_mup": f"slice + {MUP_PLOT_LABEL}",
    "2-6 WS slice_with_mup": f"slice + {MUP_PLOT_LABEL}",
    "2-8 WS slice_with_mup": f"slice + {MUP_PLOT_LABEL}",
    "2-4 WS slice": "slice",
    "2-6 WS slice": "slice",
    "2-8 WS slice": "slice",
    "2-4 WS snp_slice_with_mup": f"snp + slice + {MUP_PLOT_LABEL}",
    "2-6 WS snp_slice_with_mup": f"snp + slice + {MUP_PLOT_LABEL}",
    "2-8 WS snp_slice_with_mup": f"snp + slice + {MUP_PLOT_LABEL}",
    "4-6 WS slice_with_mup": f"slice + {MUP_PLOT_LABEL}",
    "4-8 WS slice_with_mup": f"slice + {MUP_PLOT_LABEL}",
    "4-6 WS slice": "slice",
    "4-8 WS slice": "slice",
    "4-6 WS snp_slice_with_mup": f"snp + slice + {MUP_PLOT_LABEL}",
    "4-8 WS snp_slice_with_mup": f"snp + slice + {MUP_PLOT_LABEL}",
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
        current_stage.loc[:, metric] = current_stage[metric].rolling(smoothing_window, win_type='gaussian',
                                                                     min_periods=1).mean(std=smoothing_window / 10)
        # current_stage.loc[:, metric] = current_stage[metric].ewm(alpha=0.01).mean()
        data.loc[data['warmstart_stage'] == warmstart_stage] = current_stage
    return data


def collect_data_for_seeds(
        results_dir: Path,
        seeds: list[int],
        x_axis: str,
        metric: str,
        smoothing: bool,
        smoothing_window: int,
        use_first_stage_warmstarting: bool,
        recompute_results: bool,
        calculate_perplexity: bool = False,
) -> pd.DataFrame:
    data_list = []
    for seed in seeds:
        try:
            seed_dir = results_dir / f"seed={seed}"
            parquet_file = seed_dir / "tb_logs.parquet"
            if recompute_results:
                create_res_recursive(seed_dir, recompute_results=recompute_results)
            if parquet_file.exists():
                data_seed = pd.read_parquet(parquet_file, columns=[x_axis, metric, 'warmstart_stage'])
            else:
                data_seed = create_res_recursive(seed_dir)[[x_axis, metric, 'warmstart_stage']]

            if smoothing:
                data_seed = smooth_data(data_seed, smoothing_window, metric)

            if calculate_perplexity and "Loss" in metric:
                # Convert loss to perplexity
                data_seed[metric] = np.exp(data_seed[metric])

            if not use_first_stage_warmstarting and data_seed['warmstart_stage'].max() > 1:
                removed_data = data_seed[data_seed['warmstart_stage'] == 1]
                data_seed = data_seed[data_seed['warmstart_stage'] > 1]
                data_seed[x_axis] -= removed_data[x_axis].max()

            data_seed.drop(columns=['warmstart_stage'], inplace=True)
            data_seed['seed'] = seed  # Add seed information to data

            data_list.append(data_seed)
        except Exception as e:
            print(f"Error in {results_dir} with seed {seed}: {e}")

    assert len(data_list) > 0, f"No data found for seeds {seeds} in {results_dir}."
    data = pd.concat(data_list, ignore_index=True)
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
    seeds: list[int] = [444],
    recompute_results: bool = False,
    calculate_perplexity: bool = False,
    highlight_tail_pct: float | None = None,
    tail_style: dict | None = None,
) -> None:
    """
    Plots the results for the given result directories with matching run_names.
    """

    if tail_style is None:
        tail_style = {
            "linewidth": 3,
            "alpha": 0.9,
            "zorder": 5,        # draw on top
            "linestyle": "-",    # keep solid to avoid new legend entry
        }

    tail_coordinates = []
    results_dirs = [Path(results_dir) for results_dir in results_dirs]

    for run_name, results_dir, style in zip(run_names, results_dirs, styles):
        # Collect data from seeds
        data = collect_data_for_seeds(
            results_dir=results_dir,
            seeds=seeds,
            x_axis=x_axis,
            metric=metric,
            smoothing=smoothing,
            smoothing_window=smoothing_window,
            use_first_stage_warmstarting=use_first_stage_warmstarting,
            recompute_results=recompute_results,
            calculate_perplexity=calculate_perplexity,
        )

        data.replace([np.inf, -np.inf], np.nan, inplace=True)
        data.dropna(inplace=True, axis=0)

        if 'marker' in style:
            style["markevery"] = np.linspace(0, len(data) - 1, num=20, dtype=int)

        if run_name in COLOR_DICT:
            style["color"] = COLOR_DICT[run_name]
        if run_name in NAMES_DICT:
            run_name = NAMES_DICT[run_name]

        sns.lineplot(data=data, x=x_axis, y=metric, label=run_name, ax=ax, errorbar='se', **style)

        if highlight_tail_pct:

            ax_ins, coordinates = add_tail_highlight(
                ax,                       # host axis
                frac=highlight_tail_pct,  # fraction of data to highlight
                x_scale="log",
                inset=True,               # False for only the rectangle
            )
            tail_coordinates.append(coordinates)

    if highlight_tail_pct:
        # add dashed rectangle to host axis
        x0s, y0s, x1s, y1s = [], [], [], []
        for x0, y0, x1, y1 in tail_coordinates:
            x0s.append(x0)
            y0s.append(y0)
            x1s.append(x1)
            y1s.append(y1)

        dashed_rectangle(ax, ax_ins, min(x0s), min(y0s), max(x1s), max(y1s))

    if remove_x_labels:
        ax.set_xlabel("")
    else:
        ax.set_xlabel(x_axis if x_axis != "flops" else "FLOPs")

    if remove_y_labels:
        ax.set_ylabel("")
    elif calculate_perplexity:
        ax.set_ylabel(f"Perplexity of {metric}", fontsize=21)
    else:
        ax.set_ylabel(metric, fontsize=21)

    if remove_legend:
        ax.get_legend().remove()
    else:
        ax.legend(fontsize=20)
    if x_limits is not None:
        ax.set_xlim(x_limits)
    if y_limits is not None:
        ax.set_ylim(y_limits)
    if subtitle is not None:
        ax.set_title(subtitle, fontsize=28)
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
        style["linewidth"] = 3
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
    seeds: list[int] = [444],
    calculate_perplexity: bool = False,
) -> None:
    """
    Plots all variations of axes and metrics for the results for the given result directories.
    The run_name at each index of run_names should match the results_dir at the same index in results_dirs.
    """
    if recompute_results:
        for result_dir in results_dirs:
            for seed in seeds:
                create_res_recursive(result_dir / f"seed={seed}", recompute_results=recompute_results)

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
                seeds=seeds,
                calculate_perplexity=calculate_perplexity,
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
    parser.add_argument("--calculate_perplexity",
                        action="store_true",
                        help="Whether to calculate the perplexity of the metric (applied for loss only).")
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
    parser.add_argument("--seeds",
                        type=int,
                        nargs='+',
                        default=[444],
                        help="The seeds for the experiment.")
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
        seeds=args.seeds,
        calculate_perplexity=args.calculate_perplexity,
    )
