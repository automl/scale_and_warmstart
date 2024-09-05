import lightning as L
from pathlib import Path
from typing import Any

from saws.checkpointer import CheckpointManager
from saws.config.warmstart_config import WarmstartConfig


class Warmstarter:

    def __init__(self, config: WarmstartConfig, target_model: Any) -> None:
        self.warmstart_config = config
        self.base_model_path = config.base_model_path
        self.target_model = target_model
        
    def trigger(self, states: dict[str, Any]) -> dict[str, Any]:
        """Warmstart the target model using the base model.
        """
        ckpt_manager = CheckpointManager(
            fabric=L.Fabric(devices="auto", strategy="auto"),
            save_dir=None,
            load_dir=Path(self.warmstart_config.base_model_path),
            update_every_k=None,
            save_every_k=1,  # crucial that one of the `save_*` is set to store `model_0.pth`
        )
        # Load the base model
        _states, _ = ckpt_manager.load_checkpoint(
            state=None,  # `None` here ensures `_states` does not overwrite the `state` values
            train_step=None
        )
        if self.warmstart_config.buffer_logging:
            # Training steps buffer loaded from the base model training steps
            self.warmstart_config.set_warmstart_steps_buffer(_states["train_steps"])
        if self.warmstart_config.restart_dataloader:
            # Resume the dataloader, if `restart_dataloader` is False
            _states["data_loader_steps"] = 0

        # Execute the warmstart function (a partial function)
        self.warmstart_config.warmer()(_states["model"], self.target_model)
        _states["model"] = self.target_model

        _valid_state_list = ["model", "optimizer", "torch_scheduler", "data_loader_steps"]
        # Removing all other elements from the states except the model (and optimizer)
        _states = {k: v for k, v in _states.items() if k in _valid_state_list}
        if not self.warmstart_config.retain_optimizer:
            # Load the states only if the optimizer is to be retained
            del _states["optimizer"]
            del _states["torch_scheduler"]
        return _states