"""This is a custom implementation for pretraining language models with litgpt and a simple version for getting
started."""

from __future__ import annotations

import os
from itertools import islice
import numpy as np
from pathlib import Path
import time
from typing import Any, Dict

import lightning as L
import torch
import torch.nn as nn
import yaml
from litgpt.utils import CycleIterator, init_out_dir
from mup import MuAdamW, set_base_shapes
from torch.utils.data import DataLoader

from saws.config.data_config import DataHandler
from saws.config.train_config import TrainConfig
from saws.config.warmstart_config import WarmstartConfig
from saws.lr_schedule import LRScheduler
from saws.model import GPT_Scales, file_data_share, initialize_weights
from saws.tblog_utils import load_tb, create_res_recursive
from saws.checkpointer import CheckpointManager
from saws.warmstart.warmstarter import Warmstarter
from saws.utils import get_effective_batch_size, get_total_data_loader_steps


os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def main(
    fabric: L.Fabric,
    data: DataHandler,
    train_args: TrainConfig,
    out_dir: Path = Path(__file__).parent.parent / "output",
    access_internet: bool = True,
) -> dict:
    fabric.launch()
    fabric.seed_everything(train_args.seed)
    out_dir = init_out_dir(out_dir)

    # Initialize state
    states, ckpt_manager = init_state(
        fabric=fabric,
        train_args=train_args,
        out_dir=out_dir,
    )
    device_count = train_args.devices

    fabric.print(f"Device count:{device_count}")
    fabric.print(f"Current strategy {fabric.strategy}")

    assert train_args.accumulation_iters > 0, "`accumulation_iters` should be a positive integer"

    effective_batch_size = get_effective_batch_size(
        device_count,
        train_args.accumulation_iters,
        train_args.micro_batch_size,
    )
    fabric.print(f"Effective batch size for this setup is {effective_batch_size}")

    micro_batch_size = train_args.micro_batch_size
    block_size = train_args.block_size
    num_workers_data_loader = train_args.num_workers_data_loader

    fabric.print(f"Number of trainable parameters: {train_args.trainable_params:,}")

    # Setting up the data with the relevant tokenizer
    data.load_data_loaders(
        batch_size=micro_batch_size,
        block_size=block_size,
        access_internet=access_internet,
        num_workers=num_workers_data_loader
    )

    train_dataloader = data.data_loaders["train"]
    val_dataloader = data.data_loaders["validation"]

    train_dataloader, val_dataloader = fabric.setup_dataloaders(train_dataloader, val_dataloader)
    fabric.print(f"Steps for training an epoch per device: {len(train_dataloader)}")
    fabric.print(f"Steps for validation per device: {len(val_dataloader)}")

    _info = {
        "parameters": train_args.trainable_params,
        "effective_batch_size": effective_batch_size,
        "devices": device_count,
        "scales": {
            "d_model": train_args.model_config.d_model,  # type: ignore
            "n_head": train_args.model_config.n_head,  # type: ignore
            "n_layer": train_args.model_config.n_layer,  # type: ignore
            "block_size": train_args.block_size,
        },
    }
    with open(out_dir / "info.yaml", "w") as f:
        yaml.dump(_info, f)

    train_args.write_yaml(out_dir / "train_config_post_init.yaml", ignore_defaults=False)

    train_time = time.time()

    # Training and Validation
    result = train(
        fabric=fabric,
        states=states,
        effective_batch_size=effective_batch_size,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        train_args=train_args,
        ckpt_manager=ckpt_manager,
    )
    end_time = time.time() - train_time
    print(f"Device {fabric.global_rank} - Train Time: {(end_time):.3f}s")
    avg_train_time = fabric.all_reduce(torch.tensor(end_time), reduce_op="mean")
    fabric.print(f"The average training time is {(avg_train_time):.3f}s")

    fabric.barrier()
    # storing the final checkpoint always
    ckpt_manager.save_checkpoint(state=states, train_step=states["train_steps"])
    create_res_recursive(out_dir)

    if train_args.save_state_path is not None:
        result_path = train_args.save_state_path / "result.yaml"
        with result_path.open(mode="w", encoding="utf-8") as file:
            yaml.dump(result, file)

    if fabric.device.type == "cuda":
        fabric.print(f"Memory used: {torch.cuda.max_memory_allocated() / 1e9:.02f} GB")

    return result


def init_state(
    fabric: L.Fabric,
    train_args: TrainConfig,
    out_dir: Path,
    save_init_state: bool = True,
) -> tuple[dict, CheckpointManager]:
    """Initialize the state for training.

    Args:
        fabric: The fabric object
        train_args: The training configuration
        out_dir: The output directory where the logs and checkpoints will be saved
            If `save_state_path` is not provided, the state checkpoints will be saved here
        save_init_state: Whether to save the initial state, especially the initialization weights

    Returns:
        dict: The state for training

    """
    if train_args.logging_args.log_dir is None:
        train_args.logging_args.log_dir = out_dir / "logs"

    train_args.logging_args.start_logger()
    # accessing this attribute here so base and delta models
    # can be garbage collected before the target model is loaded
    mup_base_shape = train_args.mup_base_shape
    states: Dict[str, Any] = {
        "train_tokens": 0,
        "train_steps": 0,
        "lr_scheduler": None,
    }
    states["model"] = GPT_Scales(train_args.model_config, mup_init=mup_base_shape is not None)

    if mup_base_shape is not None:
        set_base_shapes(states["model"], mup_base_shape, rescale_params=train_args.load_state_path is None)

    if train_args.deepseek_hparams:
        fabric.print(f"Changing weight_init_type from {train_args.weight_init_type} to DeepSeek")
        train_args.weight_init_type = "DeepSeek"

    # Note: Does not work when setting a path for base shape mup. Maybe remove the argument and use the other arg
    init_std = initialize_weights(
        fabric=fabric,
        model=states["model"],
        mup_base_scales=train_args.mup_base_scales,
        init_type=train_args.weight_init_type,
    )

    # TODO: how to init model weights correctly
    if not train_args.mup_base_shape or train_args.use_global_learning_rate:
        fabric.print(f"Using global learning rate with lr {train_args.max_lr}")
        states["optimizer"] = torch.optim.AdamW(
            states["model"].parameters(),
            lr=train_args.max_lr,
            weight_decay=train_args.true_weight_decay,
            betas=(train_args.adam_beta_1, train_args.adam_beta_2),
            eps=train_args.adam_eps,
        )
    else:
        fabric.print(f"Using MuP Optimizer with lr {train_args.max_lr}")
        states["optimizer"] = MuAdamW(
            states["model"].parameters(),
            lr=train_args.max_lr,
            weight_decay=train_args.true_weight_decay,
            betas=(train_args.adam_beta_1, train_args.adam_beta_2),
            eps=train_args.adam_eps,
        )


    states["model"] = fabric.setup_module(states["model"])
    states["optimizer"] = fabric.setup_optimizers(states["optimizer"])
    states["lr_scheduler"] = train_args.lr_scheduler = LRScheduler(
        fabric=fabric,
        optimizer=states["optimizer"],
        **train_args.lr_scheduler_args,
    )
    if train_args.save_state_path is None:
        train_args.save_state_path = out_dir

    # handling `save_wsd` checkpointing
    if train_args.save_wsd:
        # adding the WSD steps
        train_args.save_step_list = [
            0,
            train_args.lr_scheduler.n_warmup,
            train_args.lr_scheduler.n_middle,
            train_args.lr_scheduler.max_steps,
        ]
        # add checkpoints at 10%, 25%, 50%, 70%, 90%
        train_args.save_step_list.extend(
            (np.array([0.1, 0.25, 0.5, 0.7, 0.9, 0.95]) * train_args.lr_scheduler.max_steps).tolist()
        )
        train_args.save_step_list = [int(s) for s in sorted(train_args.save_step_list)]

    # creating the checkpoint controller
    ckpt_manager = CheckpointManager(
        fabric=fabric,
        save_dir=train_args.save_state_path,
        load_dir=train_args.load_state_path,
        update_every_k=train_args.update_every_k,
        save_every_k=train_args.save_every_k,
        save_last_k=train_args.save_last_k,
        save_top_k=train_args.save_top_k,
        save_weights_only=train_args.save_weights_only,
        save_step_list=train_args.save_step_list,
    )
    # Inject warmstarting
    if train_args.warmstart_config.is_active():
        warm = Warmstarter(
            fabric=fabric,
            config=train_args.warmstart_config,
            target_model=states["model"],  # NOTE: `states["model"]` is pass-by-reference in `.trigger()`
        )
        _states = warm.trigger()  # NOTE: the main warmstarting statement in the init state
        for k, v in _states.items():
            # copies the `model` and `data_loader_steps` from the warmstarting base model
            # to copy optimizer states, if available
            states[k] = v

    # Save the weights at initialization
    if save_init_state:
        # a temporary object to ensure the initialization weights are always saved
        CheckpointManager(
            fabric=fabric,
            save_dir=train_args.save_state_path,
            load_dir=train_args.load_state_path,
            update_every_k=None,
            save_every_k=1,  # crucial that one of the `save_*` is set to store `model_0.pth`
        ).save_checkpoint(
            state=states,
            train_step=states["train_steps"],
        )

    # Load checkpoint state
    # NOTE: if this exists, overwrites all warmstarted related changes from above, as desired
    if train_args.load_state_path is not None:
        # load the state here
        _, _ = ckpt_manager.load_checkpoint(states)

    return states, ckpt_manager


def train(
    fabric: L.Fabric,
    states: dict,
    train_args: TrainConfig,
    effective_batch_size: int,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    ckpt_manager: CheckpointManager,
) -> dict[str, int | list[float] | None]:
    max_seq_length = train_args.block_size
    logger = train_args.logging_args
    tokens_per_minibatch_step = train_args.block_size * effective_batch_size
    accumulation_iters = train_args.accumulation_iters

    result: dict[str, int | list[float] | None] = {
        "train_steps": 0,
        "val_loss": None,
        "train_loss": None,
        "finished": False
    }

    loop_iters = 0
    device_running_loss = 0
    cumulative_time = 0
    last_step = False
    exit_loop = False

    # wait for all processes
    fabric.barrier()

    # Let's use cycleiterator to do max tokens...
    train_iterator = CycleIterator(train_dataloader)
    #######################################################
    data_loader_steps_elapsed = get_total_data_loader_steps(
        states["train_tokens"],  # crucial variable set from past checkpoints, optionally
        train_args.block_size,
        train_args.devices,
        train_args.accumulation_iters,
        train_args.micro_batch_size,
    )
    start = time.time()
    for _ in islice(train_iterator, 0, data_loader_steps_elapsed):
        pass
    fabric.print(f"\n\nTime taken to resume (if applicable) the dataloader: {time.time() - start}\n\n")
    #######################################################

    train_loop_start = time.time()
    start_time = time.time()
    # main training loop
    for _idx, batch in enumerate(train_iterator):
        is_accumulating = ((loop_iters + 1) % accumulation_iters) != 0

        if (states["train_steps"] + 1 == train_args.train_steps or
                states["train_steps"] + 1 == train_args.early_stopping_train_steps):
            last_step = True

        if loop_iters == 0:
            start_time = time.time()

        # Properly adjust the dimensions
        actual_seq_len = batch.size(1)
        if actual_seq_len <= max_seq_length:
            # For short sequences, use all but the last token for input
            # and all but the first token for targets
            input_ids = batch[:, :-1].contiguous().long()
            targets = batch[:, 1:].contiguous().long()
        else:
            # For long sequences, use standard slicing
            input_ids = batch[:, :max_seq_length].contiguous().long()
            targets = batch[:, 1 : max_seq_length + 1].contiguous().long()
        # input_ids = batch[:, 0:max_seq_length].contiguous().long()
        # targets = batch[:, 1 : (max_seq_length + 1)].contiguous().long()

        # Setting the tensorboard logging step index
        _logging_steps = states["train_steps"]

        with fabric.no_backward_sync(module=states["model"], enabled=is_accumulating):
            logits = states["model"](input_ids)
            logger.output_logits_mean(
                logits=logits,
                step=_logging_steps,
                fabric=fabric,
                is_accumulating=is_accumulating,
                accumulation_iters=accumulation_iters,
                last=last_step,
            )
            logger.output_logits_max(
                logits=logits,
                step=_logging_steps,
                fabric=fabric,
                is_accumulating=is_accumulating,
                last=last_step,
            )
            logger.max_attention_logits_per_layer(
                attn_logits=file_data_share.layer_wise_max_attn_weight,
                step=_logging_steps,
                fabric=fabric,
                is_accumulating=is_accumulating,
                last=last_step,
            )
            logger.max_attention_logits_all(
                attn_logits=file_data_share.layer_wise_max_attn_weight,
                step=_logging_steps,
                fabric=fabric,
                is_accumulating=is_accumulating,
                last=last_step,
            )
            logger.l1_norm_activations_per_layer(
                model=states["model"],
                val_dataloader=val_dataloader,
                step=_logging_steps,
                max_seq_length=max_seq_length,
                is_accumulating=is_accumulating,
            )
            logits = logits.reshape(-1, logits.size(-1))
            targets = targets.reshape(-1)
            loss = nn.functional.cross_entropy(logits, targets)

            if getattr(train_args, "z_loss_eps", None) is not None:
                # implementation from
                # https://github.com/mlfoundations/open_lm/blob/c0f131958abeab17b691930c5182cc9abe74e37b/open_lm/losses.py#L21
                z_loss = train_args.z_loss_eps * torch.square(torch.logsumexp(logits, dim=-1)).mean()
                loss += z_loss
            fabric.backward(loss / accumulation_iters)
            device_running_loss += loss.item() / accumulation_iters
    
        fabric.print(f"Loop Iteration {loop_iters} - Device {fabric.global_rank} - Micro Batch Loss {loss.item()} ")

        if not is_accumulating:
            if train_args.clip_max_norm is not None or train_args.clip_max_val is not None:
                fabric.clip_gradients(
                    states["model"],
                    states["optimizer"],
                    max_norm=train_args.clip_max_norm,
                    clip_val=train_args.clip_max_val,
                )
            logger.mean_l1_weight_norm(model=states["model"], step=_logging_steps, last=last_step)
            logger.mean_l2_weight_norm(model=states["model"], step=_logging_steps, last=last_step)
            logger.total_l1_norm(model=states["model"], step=_logging_steps, last=last_step)
            logger.total_l2_norm(model=states["model"], step=_logging_steps, last=last_step)
            logger.l1_norm_per_layer(model=states["model"], step=_logging_steps, last=last_step)
            logger.l2_norm_per_layer(model=states["model"], step=_logging_steps, last=last_step)
            logger.total_gradient_norm(model=states["model"], step=_logging_steps, last=last_step)
            logger.gradient_norm_per_layer(model=states["model"], step=_logging_steps, last=last_step)
            logger.learning_rate(optimizer=states["optimizer"], step=_logging_steps, last=last_step)
            logger.weight_spectra_max(model=states["model"], step=_logging_steps, last=last_step)
            logger.weight_spectra_diff(model=states["model"], step=_logging_steps, last=last_step)

            states["optimizer"].step()
            logger.optimizer_stats(step=states["train_steps"], optimizer=states["optimizer"])
            states["optimizer"].zero_grad()
            states["lr_scheduler"].step()
            end_time = time.time()

            total_batch_time = fabric.all_reduce(torch.tensor(end_time - start_time), reduce_op="mean")
            current_throughput = tokens_per_minibatch_step / total_batch_time

            cumulative_time += total_batch_time
            avg_batch_time = cumulative_time / (states["train_steps"] + 1)
            result["avg_batch_time"] = avg_batch_time.item() if isinstance(avg_batch_time, torch.Tensor) else avg_batch_time
            avg_throughput = tokens_per_minibatch_step / avg_batch_time
            # get the mean loss from all devices
            loss = fabric.all_reduce(torch.tensor(device_running_loss), reduce_op="mean")
            result["train_loss"] = loss.item()
            logger.train_loss(loss=loss, step=_logging_steps, last=last_step)
            fabric.print(
                f"Train Step {states['train_steps']} - Tokens {states['train_tokens']} - Total Loss {loss.item()}"
                f" - Current Throughput {current_throughput} - Avg Throughput {avg_throughput}"
            )
            # main increment to step counter
            states["train_steps"] += 1
            # adds all the tokens processed in the current step from the effective batch size
            states["train_tokens"] += tokens_per_minibatch_step
            
            device_running_loss = 0
            loop_iters = 0
            if last_step is True:
                # NOTE: main flag to exit the loop over the entire training dataset
                result["finished"] = True
                exit_loop = True
        else:
            loop_iters += 1

        torch.cuda.empty_cache()
        # validation loop
        if (
            states["train_steps"] % train_args.validate_every == 0 or states["train_steps"] == 1 or last_step is True
        ) and not is_accumulating:
            val_loss = validate(
                fabric,
                states["model"],
                val_dataloader,
                max_seq_length,
                train_args.max_val_steps,
            )
            logger.validation_loss(val_loss, step=_logging_steps, last=last_step)
            fabric.print(f"Validation Loss: {val_loss}")
            result["train_steps"] = states["train_steps"]
            result["val_loss"] = val_loss.detach().cpu().numpy().tolist()
            torch.cuda.empty_cache()
        
        # checkpoint saving, accounting for gradient accumulation
        if not is_accumulating:
            states["lr_scheduler"] = train_args.lr_scheduler
            ckpt_manager.save_checkpoint(
                state=states,
                train_step=states["train_steps"],
                last_step=last_step,
            )
            if train_args.save_state_path is not None:
                result_path = train_args.save_state_path / "result.yaml"
                with result_path.open(mode="w", encoding="utf-8") as file:
                    yaml.dump(result, file)

            # NOTE: mandatory checkpoint updating esp. to ensure the bigger models get fair resume
            if train_args.update_every_k is None:
                CheckpointManager(
                    fabric=fabric,
                    save_dir=train_args.save_state_path,
                    load_dir=train_args.load_state_path,
                    update_every_k=10,
                ).save_checkpoint(
                    state=states,
                    train_step=states["train_steps"],
                )

        file_data_share.clear_data()

        if exit_loop is True:
            break
    # end of training loop
    result["train_loop_time"] = time.time() - train_loop_start
    logger.close()

    return result


@torch.no_grad()
def validate(
    fabric: L.Fabric,
    model: nn.Module,
    val_dataloader: DataLoader,
    max_seq_length: int,
    max_val_steps: int | None = None,
) -> torch.Tensor:
    fabric.barrier()
    model.eval()

    step = 0
    val_losses = []
    for step, batch in enumerate(val_dataloader):
        if max_val_steps and step >= max_val_steps:
            break
        if batch.size(1) < max_seq_length + 1:
            # Handle short sequences differently
            input_ids = batch[:, :-1].contiguous().long()
            targets = batch[:, 1:].contiguous().long()
        else:
            input_ids = batch[:, :max_seq_length].contiguous().long()
            targets = batch[:, 1 : max_seq_length + 1].contiguous().long()
        logits = model(input_ids)
        logits = logits.reshape(-1, logits.size(-1))
        targets = targets.reshape(-1)

        loss = nn.functional.cross_entropy(logits, targets)
        val_losses.append(loss)
    else:
        # if no break is taken
        fabric.print(f"Validation data is exhausted in {step} steps")

    val_loss = torch.stack(val_losses).mean().detach().item()
    total_val_loss = fabric.all_reduce(torch.tensor(val_loss), reduce_op="mean")
    model.train()
    fabric.barrier()
    return total_val_loss
