from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from jsonargparse import CLI
from matplotlib import pyplot as plt

from saws import TrainConfig
from saws.config import PipelineConfig
from saws.config.yaml_utils import path_constructor
from tbparse import SummaryReader


def read_logs(dir_path: Path) -> pd.DataFrame:
    """
    Reads the tensorboard logs and returns them as a DataFrame.
    """
    reader = SummaryReader(str(dir_path / "logs"), extra_columns={"wall_time"}, event_types={"scalars"})
    df = reader.scalars

    # add wall_time as logged metric
    wall_time = df.groupby('step').agg({'wall_time': lambda x: int(np.mean(x))})
    wall_time = wall_time - wall_time.min()
    df = pd.pivot_table(df, values="value", columns="tag", index="step")
    df['wall_time'] = wall_time
    return df.reset_index()


def calculate_flops(steps: pd.Series, info: dict) -> pd.Series:
    """
    Calculates the number of FLOPs for each step based on the 6ND formula used in
    https://arxiv.org/pdf/2203.15556 and https://arxiv.org/pdf/2001.08361
    """
    tokens_per_step = info['scales']['block_size'] * info['effective_batch_size']
    parameters = info['parameters']
    return steps * (tokens_per_step * parameters * 6)


def create_res_recursive(result_dir: Path | str, recompute_results=False) -> pd.DataFrame:
    """
    Recursively creates the results for the given result directory.
    """
    parquet_file = Path(result_dir) / "tb_logs.parquet"
    if parquet_file.exists() and not recompute_results:
        return pd.read_parquet(parquet_file)

    tb_logs = read_logs(result_dir)

    yaml.SafeLoader.add_constructor('!path', path_constructor)
    with (result_dir / "info.yaml").open(encoding="utf-8") as yaml_file:
        info = yaml.safe_load(yaml_file)
    tb_logs['flops'] = calculate_flops(tb_logs['step'], info)
    tb_logs['warmstart_stage'] = 0

    with (result_dir / "train_config_post_init.yaml").open(encoding="utf-8") as yaml_file:
        config = yaml.safe_load(yaml_file)

    if "warmstart_config" in config and config["warmstart_config"]["activate"]:
        warm_tb_logs = create_res_recursive(config["warmstart_config"]["base_model_path"], recompute_results)
        tb_logs['step'] += warm_tb_logs['step'].max()
        tb_logs['flops'] += warm_tb_logs['flops'].max()
        tb_logs['wall_time'] += warm_tb_logs['wall_time'].max()
        tb_logs['warmstart_stage'] += 1

        tb_logs = pd.concat([warm_tb_logs, tb_logs], ignore_index=True)

    tb_logs.to_parquet(parquet_file)
    return tb_logs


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
                 x_axis: str = "flops",
                 metric: str = "Validation Loss",
                 smoothing=True,
                 smoothing_window: int = 20,
                 use_first_stage_warmstarting : bool = False) -> None:
    """
    Plots the results for the given result directories with matching run_names.
    """
    results_dirs = [Path(results_dir) for results_dir in results_dirs]
    output_dir = Path(output_dir)
    fig, ax = plt.subplots()
    y_values = np.array([])

    for run_name, results_dir in zip(run_names, results_dirs):
        parquet_file = results_dir / "tb_logs.parquet"
        if parquet_file.exists():
            data = pd.read_parquet(parquet_file, columns=[x_axis, metric, 'warmstart_stage'])
        else:
            data = create_res_recursive(results_dir)[[x_axis, metric, 'warmstart_stage']]
        data.dropna(inplace=True, axis=0)

        if not use_first_stage_warmstarting and data['warmstart_stage'].max() > 0:
            data = data[data['warmstart_stage'] > 0]
        data.drop(columns=['warmstart_stage'], inplace=True)

        if smoothing:
            bins = int(len(data) / smoothing_window)
            data['x_bin'] = pd.cut(data[x_axis], bins=bins)
            data = data.groupby('x_bin', observed=False).agg({x_axis: 'mean', metric: 'mean'}).reset_index(drop=True)

        sns.lineplot(data=data, x=x_axis, y=metric, ax=ax, label=run_name)
        y_values = np.concatenate([y_values, data[metric].values])
    ax.set_xlabel(x_axis)
    ax.set_ylabel(f"{metric} smoothed" if smoothing else metric)
    ax.set_ylim(learning_curve_outlier_removal_iqr(y_values))

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{metric}_{x_axis}.png")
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
        recompute_results: bool = False
) -> None:

    """
    Plots all variations of axes and metrics for the results for the given result directories.
    The run_name at each index of run_names should match the results_dir at the same index in results_dirs.
    """
    if recompute_results:
        for result_dir in results_dirs:
            create_res_recursive(result_dir, recompute_results=recompute_results)

    for metric in metrics:
        for x_axis in x_axes:
            plot_results(
                results_dirs,
                run_names,
                output_dir,
                x_axis=x_axis,
                metric=metric,
                smoothing=smoothing,
                smoothing_window=smoothing_window,
                use_first_stage_warmstarting=use_first_stage_warmstarting,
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
                        choices=["step", "wall_time", "flops"],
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
    return parser.parse_args()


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
    )
