from __future__ import annotations

from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from typing import Any, Literal
import yaml

from saws.warmstart.utils import (
    pad_zeros_model, 
    slice_from_base_to_target, 
    shrink_and_perturb,
)

WARMSTARTING_MAP = {
    "zeros": pad_zeros_model,
    "zeros_with_mup": partial(pad_zeros_model, mup_init=True),
    "slice": slice_from_base_to_target,
    "slice_with_mup": partial(slice_from_base_to_target, mup_init=True),
    "snp": shrink_and_perturb,
    "snp_zeros": partial(shrink_and_perturb, warm_type="zeros"),
    "snp_zeros_with_mup": partial(shrink_and_perturb, warm_type="zeros", perturbation_sigma=1.0, mup_init=True),
    "snp_slice": partial(shrink_and_perturb, warm_type="slice"),
    "snp_slice_with_mup": partial(shrink_and_perturb, warm_type="slice", perturbation_sigma=1.0, mup_init=True),
    "snp_with_mup": partial(shrink_and_perturb, perturbation_sigma=1.0, mup_init=True),
}


@dataclass
class WarmstartConfig:
    """Configuration class for warmstarting a model.
    """
    activate: bool = False
    base_model_path: str | None = None

    warmstart_type: Literal[WARMSTARTING_MAP.keys()] = "zeros"
    warmstarting_args: dict[str, Any] | None = None
    
    retain_optimizer: bool = False
    
    restart_dataloader: bool = True

    def __post_init__(self):
        if self.warmstarting_args is None:
            self.warmstarting_args = {}

        if self.activate:
            assert self.base_model_path, "Base model path must be provided for warmstarting."
            assert Path(self.base_model_path).exists(), \
                f"Base model path {self.base_model_path} does not exist."
        self.base_model_path = Path(self.base_model_path)

    def warmer(self) -> partial:
        return partial(
            WARMSTARTING_MAP[self.warmstart_type],
            **self.warmstarting_args
        )

    def is_active(self) -> bool:
        return self.activate

    def from_path(self, path: str | Path) -> None:
        with open(path, "r") as f:
            config = yaml.safe_load(f)
        for key, value in config.items():
            setattr(self, key, value)

    def to_dict(self):
        return {field.name: getattr(self, field.name) for field in fields(self)}
    
    def set_path(self, path: str | Path) -> None:
        if isinstance(path, str):
            path = Path(path)
        self.base_model_path = path

    __dict__ = to_dict
# end of file