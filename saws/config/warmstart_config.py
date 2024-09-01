from __future__ import annotations

from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from typing import Any, Literal
import yaml

from saws.warmstart.utils import pad_zeros_model, slice_from_base_to_target, shrink_and_perturb


WARMSTARTING_MAP = {
    "zeros": pad_zeros_model,
    "slice": slice_from_base_to_target,
    "shrink_and_perturb": shrink_and_perturb,
}


@dataclass
class WarmstartConfig:
    """Configuration class for warmstarting a model.
    """
    activate: bool = False
    base_model_path: str | None = None

    warmstart_type: Literal["zeros", "slice"] = "zeros"
    warmstarting_args: dict[str, Any] | None = None
    
    retain_optimizer: bool = False
    restart_dataloader: bool = True
    buffer_logging: bool = False

    warmstart_steps_buffer: int = 0
    warmstart_data_buffer: int = 0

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

    def set_warmstart_steps_buffer(self, steps: int) -> None:
        """Sets the number of training steps to add for warmstarting logging.
        """
        self.warmstart_steps_buffer = steps

    def set_warmstart_data_buffer(self, steps: int) -> None:
        """Sets the number of training steps to add for warmstarting logging.
        """
        self.warmstart_data_buffer = steps

    __dict__ = to_dict
# end of file