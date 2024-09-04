"""
Creates a plot comparing using muP with new grid search on higher scales like Figure 1 in the muP paper.
For this code to work, the results directories must follow the following form:
- scale=0 # The scale must be contained in the directory name, potentially seperated by an underscore from other characters.
    - *_lr=0.01[_$] # The learning rate must be contained in the directory name seperated by an underscore.
        - result.yaml
    - *_lr=0.02[_$]
        - result.yaml
- scale=2
"""
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
import yaml
import numpy as np



def get_assignment(file_name: str, key: str) -> str:
    assignments = file_name.split('_')
    for assignment in assignments:
        split = assignment.split('=')
        if split[0] == key:
            return split[1]
    raise ValueError(f"Key {key} not found in file name {file_name}")
def parse_yaml(file_path):
    with file_path.open('r') as file:
        content = yaml.safe_load(file)
    return content


def find_subdirs_with_result_yaml(search_dir: str | Path) -> list[Path]:
    search_path = Path(search_dir)
    subdirs_with_yaml = []

    for subdir in search_path.iterdir():
        if subdir.is_dir():
            yaml_file = subdir / 'result.yaml'
            if yaml_file.is_file():
                subdirs_with_yaml.append(subdir)

    return subdirs_with_yaml


def lineplots_data(results_dir: str | Path, metric: str):
    results_dir = Path(results_dir)
    lrs = []
    losses = []
    scale = int(get_assignment(results_dir.name, 'scale'))
    subdirs = find_subdirs_with_result_yaml(results_dir)
    for subdir in subdirs:
        lrs.append(float(get_assignment(subdir.name, 'lr')))
        losses.append(parse_yaml(subdir / 'result.yaml')[metric])
    df = pd.DataFrame({'learning rate': lrs, 'loss': losses}).sort_values('learning rate', inplace=False)
    df['scale'] = scale
    return df

def plot_grid_comparison(results_dirs_sp: list[str], results_dirs_mup: list[str], metric: str, output_dir: str) -> None:
    output_dir = Path(output_dir)
    COLOR_PALETTE = sns.color_palette(plt.cm.magma(np.linspace(0.25, 0.75, len(results_dirs_sp))))

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    data_sp = []
    for results_dir_sp in results_dirs_sp:
        data_sp.append(lineplots_data(results_dir_sp, metric))
    df_sp = pd.concat(data_sp, ignore_index=True)
    sns.lineplot(data=df_sp, x='learning rate', y=f'loss', hue='scale', palette=COLOR_PALETTE, ax=axes[0])
    axes[0].set_title('SP Results')

    data_mup = []
    for results_dir_mup in results_dirs_mup:
        data_mup.append(lineplots_data(results_dir_mup, metric))
    df_mup = pd.concat(data_mup, ignore_index=True)
    sns.lineplot(data=df_mup, x='learning rate', y=f'loss', hue='scale', palette=COLOR_PALETTE, ax=axes[1])
    axes[1].set_title('MUP Results')

    # Adjust layout and share legend
    axes[0].set_xscale('log')
    axes[1].set_xscale('log')
    plt.tight_layout()
    axes[1].get_legend().remove()

    fig.savefig(output_dir / f"{metric}_grid_comparison.png")
    plt.close(fig)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dirs_sp",
                        type=str, required=True,
                        nargs='+',
                        help="A list of directories, each of which contains the standard parametrization results for one scale.")
    parser.add_argument("--results_dirs_mup",
                        type=str, required=True,
                        nargs='+',
                        help="A list of directories, each of which contains the standard parametrization results for one scale.")
    parser.add_argument("--output_dir",
                        type=str,
                        required=True,
                        help="Output directory where the figures will be saved.")
    parser.add_argument("--metric",
                        type=str,
                        default="val_loss",
                        choices=["train_loss", "val_loss"],
                        help="The list of y-axis metrics that will be plotted.")
    args = parser.parse_args()
    assert len(args.results_dirs_sp) == len(args.results_dirs_mup), "The number of results directories must be the same for both SP and MuP."
    return args


if __name__ == "__main__":
    args = get_args()
    plot_grid_comparison(args.results_dirs_sp, args.results_dirs_mup, args.metric, args.output_dir)