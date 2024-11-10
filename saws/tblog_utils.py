from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tbparse import SummaryReader

from saws.config import TrainConfig
from saws.config.yaml_utils import path_constructor
from saws.utils import calculate_flops, calculate_tokens

MODEL_HPARAMS = ["block_size", "batch_size", "d_model", "n_layer", "n_head", "head_size"]


def load_tb(
    output_dir: str | Path = "/home/samir/Desktop/Projects/HiWi-AutoML/Thesis/scaling_all_the_way/examples/output",
    train_config_file_name: str | None = "train_config_post_init",
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    log_dir = output_dir / "logs"
    reader = SummaryReader(str(log_dir))
    df = pd.pivot_table(reader.scalars, values="value", columns="tag", index="step").ffill()

    if train_config_file_name is None:
        return df

    # Get HPs from written config file
    train_config_path = output_dir / f"{train_config_file_name}.yaml"
    train_config = TrainConfig.from_path(train_config_path)
    model_config = train_config.model_config

    for hp_name in MODEL_HPARAMS:
        if hp_name == "batch_size":
            df[hp_name] = train_config.accumulation_iters * train_config.micro_batch_size
        else:
            df[hp_name] = getattr(model_config, hp_name, None)
    return df


def write_csv_exp_group(
    exp_group_res_folder: str | Path, train_config_file_name: str | None = "train_config_post_init"
) -> pd.DataFrame:
    exp_group_res_folder = Path(exp_group_res_folder)
    exp_paths = []
    exp_names = []
    for root, dirs, files in os.walk(str(exp_group_res_folder)):
        if Path(root).name == "logs" and any("tfevents" in file for file in files) and len(dirs) == 0:
            output_folder = Path(root).parent
            exp_paths.append(output_folder)
            exp_folder = output_folder.parent if output_folder.name == "output" else output_folder
            # Get relative path of the exp to the root folder as exp_name
            exp_names.append(str(exp_folder.relative_to(exp_group_res_folder)))

    dfs = []
    for path in exp_paths:
        df = load_tb(output_dir=path, train_config_file_name=train_config_file_name)
        dfs.append(df)

    concat_df = pd.concat(dfs, axis=0, keys=exp_names, names=["exp_name", "step"])
    concat_df.to_csv(str(exp_group_res_folder / "concat_results.csv"))
    return concat_df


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

def create_res_recursive(result_dir: Path | str, recompute_results=False) -> pd.DataFrame:
    """
    Recursively creates the results for the given result directory.
    """
    result_dir = Path(result_dir)
    parquet_file = result_dir / "tb_logs.parquet"
    if parquet_file.exists() and not recompute_results:
        return pd.read_parquet(parquet_file)

    tb_logs = read_logs(result_dir)

    yaml.SafeLoader.add_constructor('!path', path_constructor)
    with (result_dir / "info.yaml").open(encoding="utf-8") as yaml_file:
        info = yaml.safe_load(yaml_file)
    tb_logs['flops'] = calculate_flops(tb_logs['step'], info)
    tb_logs['tokens'] = calculate_tokens(tb_logs['step'], info)
    tb_logs['warmstart_stage'] = 1

    with (result_dir / "train_config_post_init.yaml").open(encoding="utf-8") as yaml_file:
        config = yaml.safe_load(yaml_file)

    if "warmstart_config" in config and config["warmstart_config"]["activate"]:
        warm_tb_logs = create_res_recursive(config["warmstart_config"]["base_model_path"], recompute_results)
        tb_logs['step'] += warm_tb_logs['step'].max()
        tb_logs['tokens'] += warm_tb_logs['tokens'].max()
        tb_logs['flops'] += warm_tb_logs['flops'].max()
        tb_logs['wall_time'] += warm_tb_logs['wall_time'].max()
        tb_logs['warmstart_stage'] += warm_tb_logs['warmstart_stage'].max()

        tb_logs = pd.concat([warm_tb_logs, tb_logs], ignore_index=True)

    tb_logs.to_parquet(parquet_file)
    return tb_logs