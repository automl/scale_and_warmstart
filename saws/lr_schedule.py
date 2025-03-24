from __future__ import annotations

import lightning as L
import math
from typing import Optional, List, Callable, Dict, Literal

import torch
from torch.optim.optimizer import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


class LRScheduler(_LRScheduler):
    def __init__(
        self,
        fabric: L.Fabric,
        optimizer: Optimizer,
        max_steps: int,
        min_lr: float | None = None,
        warmup_fraction: Optional[float] = 0.,
        scheduler_type: Literal["constant", "cosine", "linear"] = "constant",
        scheduler_args: Optional[Dict] = None,
        scheduler_lr_decay_factor: Optional[float] = 0.1,
        cooldown_fraction: Optional[float] = 0.,
        cooldown_type: Literal["linear"] = "linear",
        cooldown_lr_decay_factor: Optional[float] = 0.,
        last_epoch: int = -1,
    ) -> None:
        """ Learning Rate Scheduler

        Args:
            optimizer (Optimizer): Optimizer to be used.
            max_steps (int): Maximum number of steps.
            min_lr (float, optional): Minimum learning rate. Defaults to None.
            scheduler_type (str, optional): Type of scheduler. Defaults to 'constant'
            scheduler_args (Dict, optional): Arguments for the scheduler. Defaults to None.
            scheduler_lr_decay_factor (float, optional): Defaults to None
            warmup_fraction (float, optional): Fraction of steps for warmup. Defaults to None.
                0 means no warmup, 1 means warmup for the entire training duration.
            cooldown_fraction (float, optional): Fraction of steps for cooldown. Defaults to None.
                0 means no cooldown, 1 means begin cooldown for the entire training duration.
            cooldown_type (str, optional): Type of cooldown. Defaults to "linear"
            cooldown_lr_decay_factor (float, optional): Defaults to None.
        """
        self.fabric = fabric
        self.min_lr = min_lr or 0.0
        self.scheduler_type = scheduler_type
        self.scheduler_args = scheduler_args or {}
        self.warmup_fraction = (warmup_fraction or 0.)  # handles None
        self.cooldown_type = cooldown_type   # TODO: Implement sqrt cooldown_type
        self.cooldown_fraction = (cooldown_fraction or 0.)  # handles None
        self.cooldown_lr_decay_factor = cooldown_lr_decay_factor
        self.scheduler_lr_decay_factor = scheduler_lr_decay_factor

        assert (self.warmup_fraction or 0) + (self.cooldown_fraction or 0) <= 1, \
            "Sum of warmup and cooldown fractions must be less than or equal to 1."

        # Calculate the number of steps for each phase
        # assume 3 in order: warmup, middle/schedule, cooldown
        self.n_warmup = int(max_steps * self.warmup_fraction) if self.warmup_fraction else 0
        self.n_cooldown = int(max_steps * self.cooldown_fraction) if self.cooldown_fraction else 0
        self.n_middle = int(max_steps - self.n_warmup - self.n_cooldown)

        # Define end steps for each phase (assumes counter starts from 0)
        self.end_warmup_step = self.n_warmup
        self.end_middle_step = self.n_warmup + self.n_middle
        self.end_cooldown_step = max_steps
        self.max_steps = max_steps

        # Define start-end LRs for each phase
        self.init_lr = []
        self.middle_lr_start = []
        self.middle_lr_end = []
        self.cooldown_lr_start = []
        self.cooldown_lr_end = []
        for opt_group in optimizer.param_groups:
            self.init_lr.append(0.0 if self.n_warmup else opt_group["lr"])
            self.middle_lr_start.append(opt_group["lr"])
            self.middle_lr_end.append(
                self.scheduler_lr_decay_factor * self.middle_lr_start[-1]
                if scheduler_type != "constant"
                else self.middle_lr_start[-1]
            )
            # Clip values to self.min_lr if it is provided
            self.middle_lr_end[-1] = max(self.middle_lr_end[-1], self.min_lr)
            self.cooldown_lr_start.append(self.middle_lr_end[-1])
            self.cooldown_lr_end.append(
                self.cooldown_lr_decay_factor * self.cooldown_lr_start[-1]
                if self.cooldown_type != "constant"
                else self.cooldown_lr_start[-1]
            )
            # Clip values to self.min_lr if it is provided
            self.cooldown_lr_end[-1] = max(self.cooldown_lr_end[-1], self.min_lr)
        super().__init__(optimizer, last_epoch)
    # end of init

    def __getstate__(self):
        state = self.__dict__.copy()
        # Remove the unpicklable entries
        # Example: remove thread locks or other problematic objects
        if 'thread_lock' in state:
            del state['thread_lock']
        return state

    def _get_warmup_lr(self, current_step) -> List[float]:
        """Calculate LR during warmup phase"""
        lrs = [
            _lr * (current_step / self.n_warmup)
            for _lr in self.middle_lr_start
        ]
        self.fabric.print(f"Warmup LRs #{current_step}: {lrs}")
        return lrs

    def _get_cooldown_lr(self, current_step: int) -> List[float]:
        """Calculate LR during cooldown phase"""
        cooldown_progress = (current_step - self.end_middle_step) / (self.max_steps - self.n_warmup - self.n_middle)
        # Get the final LR from the main schedule
        if self.cooldown_type == 'linear':
            lrs = [
                self.middle_lr_end[_i] + (self.cooldown_lr_end[_i] - self.middle_lr_end[_i]) * cooldown_progress
                for _i, _ in enumerate(self.middle_lr_end)
            ]
        elif self.cooldown_type == 'sqrt':
            # Implementation wrt https://arxiv.org/abs/2405.18392
            # and https://github.com/epfml/schedules-and-scaling/blob/main/src/optim/utils.py#L55
            lrs = [
                self.middle_lr_end[_i] + (self.cooldown_lr_end[_i] - self.middle_lr_end[_i]) * math.sqrt(cooldown_progress)
                for _i, _ in enumerate(self.middle_lr_end)
            ]
        else:
            raise ValueError(f"Unsupported cooldown type: {self.cooldown_type}")
        self.fabric.print(f"Cooldown LRs #{current_step}: {lrs}")
        return lrs
    
    def _get_schedule_lr(self, current_step) -> List[float]:
        """Calculate LR during main schedule phase"""
        # Normalize progress through main schedule (0 to 1)
        progress = (current_step - self.n_warmup) / (self.max_steps - self.n_warmup - self.n_cooldown)

        if self.scheduler_type == 'constant':
            lrs =  self.base_lrs

        elif self.scheduler_type == 'linear':
            lrs = [
                self.middle_lr_start[_i] + (self.middle_lr_end[_i] - self.middle_lr_start[_i]) * progress
                for  _i, _ in enumerate(self.middle_lr_start)
            ]

        elif self.scheduler_type == 'cosine':
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            lrs = [
                self.middle_lr_end[_i] + (_lr - self.middle_lr_end[_i]) * cosine_decay
                for _i, _lr in enumerate(self.middle_lr_start)
            ]
        else:
            raise ValueError(f"Unsupported scheduler type: {self.scheduler_type}")
        self.fabric.print(f"Schedule LRs #{current_step}: {lrs}")
        return lrs

    def get_lr(self):
        current_step = self.last_epoch
        if self.n_warmup > 0 and current_step <= self.end_warmup_step:
            return self._get_warmup_lr(current_step)

        elif self.n_middle and current_step <= self.end_middle_step:
            return self._get_schedule_lr(current_step)

        elif self.n_cooldown and current_step <= self.end_cooldown_step:
            return self._get_cooldown_lr(current_step)
        else:
            raise ValueError("Step counter exceeds the maximum number of steps.")
