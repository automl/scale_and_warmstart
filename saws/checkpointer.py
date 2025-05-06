import lightning as L
from litgpt.utils import save_config
from pathlib import Path
import re


def save_check(func):
    """Decorator to check if the model should be saved at the current step.

    Does nothing if all conditions fail.
    """
    def wrapper(self, *args, **kwargs):
        if self.save_step_list is not None:
            ret = func(self, *args, **kwargs) if kwargs["train_step"] in self.save_step_list else None
            return ret
        saving_frequency = self.save_every_k or self.update_every_k
        if kwargs["train_step"] % saving_frequency == 0:
            return func(self, *args, **kwargs)
        if kwargs.get("last_step") is not None and kwargs.get("last_step"):
            # Call the original method if all checks pass
            return func(self, *args, **kwargs)
    return wrapper


def load_check(func):
    """Decorator to check if the model should be loaded at the current step.

    Does nothing if all conditions fail.
    """
    def wrapper(self, *args, **kwargs):
        if self.strict_load and self.load_dir is None:
            raise FileNotFoundError("No checkpoint directory provided for loading.")
        return func(self, *args, **kwargs)
    return wrapper


class CheckpointManager:
    """ Manages the saving and loading of checkpoints for the model and optimizer.

    Designed specifically to control the I/O of the state of a run from `saws.main()`.
    """
    extension = ".pth"

    def __init__(
        self,
        fabric: L.Fabric,
        load_dir: Path = None,
        save_dir: Path = None,
        base_name: str = "lit_model",
        update_every_k: int = 100,
        save_every_k: int = None,
        save_top_k: int = None,
        save_last_k: int = None,
        save_weights_only: bool = False,
        save_step_list: list[int] = None,
        strict_load: bool = False,
    ) -> None:
        self.fabric = fabric

        self.load_dir = load_dir
        self.save_dir = save_dir
        self.base_name = base_name

        self.update_every_k = update_every_k
        self.save_every_k = save_every_k
        self.save_step_list = save_step_list
        self.save_top_k = save_top_k  # TODO: add feature
        self.save_last_k = save_last_k  # TODO: add feature
        self.save_weights_only = save_weights_only  # TODO: add feature

        self.strict_load = strict_load
        
        self._greatest_step_checked = None

        # Check to ensure how checkpoints will be named: with a step-count postscript or not

        if self.save_step_list is None:
            assert bool(
                self.save_every_k or self.save_top_k or self.save_last_k or self.save_step_list
            ) != bool(self.update_every_k), "Cannot both update last checkpoint while saving a new one!"
        else:
            # Suppressing all other checkpoint controller if explicit steps are provided
            self.update_every_k = self.save_every_k = self.save_top_k = self.save_last_k = None

    def _extract_checkpoint_id(self, filename: str) -> int | None:
        pattern = rf'^{re.escape(self.base_name)}(_(\d+))?{re.escape(self.extension)}$'
        match = re.match(pattern, filename)

        if match:
            # If there's a number, return it as an integer, otherwise return -1
            return int(match.group(2)) if match.group(2) else -1
        else:
            # Return None if the filename doesn't match the pattern at all
            return None

    def _list_available_checkpoints(self) -> dict[int, Path]:
        assert self.load_dir.exists(), f"Checkpoint directory {self.load_dir} does not exist."
        checkpoints = list(self.load_dir.glob(f"{self.base_name}*{self.extension}"))
        _checkpoint_dict = dict()
        for _ckpt in checkpoints:
            key = self._extract_checkpoint_id(_ckpt.name)
            if key is not None:
                _checkpoint_dict[key] = _ckpt
            else:
                # TODO: raise a warning here
                pass
        return _checkpoint_dict

    def _get_last_checkpoint(self) -> Path | None:
        """ Returns the full path of the last available checkpoint, as per `train_steps` only.
        """
        checkpoints = self._list_available_checkpoints()
        _ckpt = None
        ckpt = None
        
        if -1 in checkpoints:
            # checking for an un-numbered checkpoint: `lit_model.pth`
            _ckpt = checkpoints[-1]
        
        if len(checkpoints) == 1:
            ckpt = list(checkpoints.values())[0]
        elif len(checkpoints) > 1:
            if max(checkpoints.keys()) == 0:
                ckpt = checkpoints[-1]
            ckpt = checkpoints[max(checkpoints.keys())]

        # tie-breaking with deeper check for train steps
        ## NOTE: the logic is more convoluted than it perhaps should be for a few reasons:
        ## 1. loading 2 checkpoints, possibly large, is generally prohibitive
        ## 2. this function is called by other functions and thus may be called frequently
        ## 3. leverages the two types/format of checkpoint naming
        if _ckpt is not None and ckpt != _ckpt:
            # if in this block, then there exists an ambiguity,
            # i.e, checkpoints of both formats exist `lit_model.pth` and also `lit_model_*.pth`
            # if len(ckpt.name.strip(self.extension).split('_')) == 3:
            if (
                self._greatest_step_checked is not None and \
                self._greatest_step_checked >= int(ckpt.name.strip(self.extension).split('_')[-1])
            ):
                # if the latest step recorded is larger than the suffix steps of a checkpoint,
                # the only possible source for this value is the `_ckpt` or `lit_model.pth
                # that is, a strong assumption that `lit_model.pth` is always the latest here
                ckpt = _ckpt
            else:
                # if the latest step recorded is smaller than the suffix steps of a checkpoint,
                # then that could mean many things: `lit_model.pth` was recorded at,
                # or earlier, or after the `_greatest_step_checked` checkpoint,
                # assuming other sources of `lit_model.pth`
                # loading the step counts from the two ambiguous checkpoints to resolve conflict
                steps_ckpt = self.fabric.load(path=ckpt, state=None, strict=False)["train_steps"]
                _steps_ckpt = self.fabric.load(path=_ckpt, state=None, strict=False)["train_steps"]
                ckpt = ckpt if steps_ckpt > _steps_ckpt else _ckpt
                # crucial update for logic to work
                self._greatest_step_checked = max(steps_ckpt, _steps_ckpt)
        return ckpt

    def _get_last_k_checkpoints(self, k: int = 1) -> Path | list[Path] | None:
        assert isinstance(k, int) and k >= 1, "k must be an integer greater than equal 1."
        if k == 1:
            return self._get_last_checkpoint()
        checkpoints = self._list_available_checkpoints()
        if len(checkpoints):
            return [checkpoints[_i] for _i in sorted(checkpoints.keys())[-k:]]
        return None

    def get_checkpoint_name(self, step: int | None = None) -> str:
        if step is not None and (
            self.save_every_k is not None or \
            self.save_step_list is not None or \
            self.save_top_k is not None or \
            self.save_last_k is not None
        ):
            return f"{self.base_name}_{step}{self.extension}"
        return f"{self.base_name}{self.extension}"

    @save_check
    def save_checkpoint(
        self,
        state: dict,
        train_step: int | None = None,
        **kwargs
    ) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_name = self.get_checkpoint_name(train_step)
        self.fabric.print(f"Saving state to {str(self.save_dir)}")

        serializable_state = {
            "model": state["model"].state_dict(),
            "optimizer": state["optimizer"].state_dict(),
            "lr_scheduler": state["lr_scheduler"].state_dict(),
        }
        for key, value in state.items():
            if key not in ["model", "optimizer"] and isinstance(value, (int, float, str, bool, list, dict)):
                serializable_state[key] = value

        if "lr_scheduler" in serializable_state:
            if "fabric" in serializable_state["lr_scheduler"]:
                del serializable_state["lr_scheduler"]["fabric"]

        self.fabric.save(Path(self.save_dir / checkpoint_name), serializable_state)
        self.fabric.print(self.save_dir.parent)
        if self.fabric.global_rank == 0:
            save_config(state["model"].config, self.save_dir)

    @load_check
    def load_checkpoint(
        self,
        state: dict | None,
        train_step: int | None = None
    ) -> tuple[dict, Path]:
        if train_step is None:
            # if train_step not provided, load the last checkpoint
            checkpoint_name = self._get_last_checkpoint()
        else:
            # if train_step is provided, load the checkpoint with the corresponding step, if present
            available_checkpoints = self._list_available_checkpoints()
            checkpoint_name = available_checkpoints.get(train_step, None)
        if checkpoint_name is None:
            raise FileNotFoundError(f"No checkpoint found in {self.load_dir}")
        self.fabric.print(f"Loading state from {str(self.load_dir)} with {checkpoint_name}")

        # Pre-process state to handle missing fabric reference in lr_scheduler
        if state and "lr_scheduler" in state:
            # Add fabric reference to scheduler if needed
            scheduler = state["lr_scheduler"]
            if hasattr(scheduler, "fabric") and scheduler.fabric is None:
                scheduler.fabric = self.fabric

        remainder = self.fabric.load(
            path=Path(self.load_dir / checkpoint_name), state=state, strict=False
        )
        # TODO: Load random states
        model_config_path = Path(self.load_dir / "model_config.yaml")
        return remainder, model_config_path
