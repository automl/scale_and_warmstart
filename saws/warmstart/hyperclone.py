import math
import numpy as np
import torch
from functools import partial

from saws.warmstart.common import get_gpt_grouping
from saws.warmstart.hyperclone_utils import (
    global_params_map,
    attn_params_map,
    mlp_params_map,
    clone_and_replace_matrix,
    clone_and_replace_vector,
    clone_positional_embedding,
)
from saws.warmstart.utils import _ddp_proof_deepcopy


# --------------------------------------------------------------------------- #
# helper: per-layer cloning
# --------------------------------------------------------------------------- #
def _clone_params_for_layer(
    layer_idx: int,
    param_op_map: dict[str, callable],
    base_grouping: dict,
    target_grouping: dict,
    base_sd: dict,
    target_sd: dict,
    snr_db=None,
    scale_q: float = 1.0,
):
    """
    Clone all parameter groups (attention, MLP, …) that belong to a single
    transformer block.

    Notes
    -----
    * “Case 1/2/3” terminology follows Appendix A of Samragh et al. 2024.
    * Optional Q-block rescaling implements Eq. (13) in the paper.
    """
    for param_group, clone_func in param_op_map.items():
        if (
            param_group in base_grouping
            and param_group in target_grouping
            and layer_idx in base_grouping[param_group]
            and layer_idx in target_grouping[param_group]
        ):
            b_key = base_grouping[param_group][layer_idx]
            t_key = target_grouping[param_group][layer_idx]
            if b_key in base_sd and t_key in target_sd:

                # main clone ----------------------------------------------------
                clone_func(
                    base_sd=base_sd,
                    target_sd=target_sd,
                    bkey=b_key,
                    tkey=t_key,
                    snr_db=snr_db,
                )

                # optional Q rescale (head-dim changed) ------------------------
                if param_group == "attn_in" and scale_q:
                    w_dst = target_sd[t_key]
                    d_out_new, d_in_new = w_dst.shape
                    if d_out_new == 3 * d_in_new:  # [Q;K;V] stacked
                        d_in_old = base_sd[b_key].shape[1]
                        if d_in_new != d_in_old:
                            # Paper, App. A, “Cloning Attention Layers”:
                            #   q  ← q * √(d_old / d_new)
                            with torch.no_grad():
                                q_block = w_dst[:d_in_new, :]
                                q_block *= scale_q
                                w_dst[:d_in_new, :] = q_block
                            target_sd[t_key] = w_dst


# --------------------------------------------------------------------------- #
# helper: clone embeddings / unembeddings / final-LN
# --------------------------------------------------------------------------- #
def _clone_global_params(
    param_op_map: dict[str, callable],
    base_grouping: dict,
    target_grouping: dict,
    base_sd: dict,
    target_sd: dict,
    snr_db: float | None = None,
):
    """
    Clone parameters that are *not* inside the transformer blocks.
    """
    for group_key, clone_func in param_op_map.items():
        if (
            group_key in base_grouping
            and group_key in target_grouping
            and base_grouping[group_key]
            and target_grouping[group_key]
        ):
            for b_key, t_key in zip(
                base_grouping[group_key], target_grouping[group_key]
            ):
                if b_key in base_sd and t_key in target_sd:
                    clone_func(
                        base_sd=base_sd,
                        target_sd=target_sd,
                        bkey=b_key,
                        tkey=t_key,
                        snr_db=snr_db,
                    )


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def hyperclone(
    base: torch.nn.Module | dict,
    target: torch.nn.Module | dict,
    retain_type: bool = True,
    snr_db: float = 0.01,
    **kwargs,
) -> torch.nn.Module | dict:
    """
    Initialise *target* with a function-preserving clone of *base* following
    HyperCloning (Samragh et al., 2024).
    """
    # -------- state-dicts ----------------------------------------------------
    if isinstance(base, torch.nn.Module):
        base = base.state_dict()
    _target = _ddp_proof_deepcopy(target)

    base_grouping = get_gpt_grouping(base)
    tgt_grouping  = get_gpt_grouping(_target)

    # -------- check width multiplier (must be integer) ----------------------
    base_n   = base_grouping["metadata"]["n_embed"]
    tgt_n    = tgt_grouping ["metadata"]["n_embed"]
    if tgt_n < base_n:
        raise ValueError("Embedding dimension multiplier must be >= 1")

    # -------- global params --------------------------------------------------
    _clone_global_params(
        global_params_map,
        base_grouping,
        tgt_grouping,
        base, _target,
        snr_db=snr_db,
    )

    # -------- final LN -------------------------------------------------------
    for b_ln, t_ln in zip(
        base_grouping ["layernorms"]["final"],
        tgt_grouping  ["layernorms"]["final"],
    ):
        if b_ln in base and t_ln in _target:
            clone_and_replace_vector(base, _target, b_ln, t_ln, snr_db=snr_db)

    # -------- positional embedding ------------------------------------------
    if "transformer.wpe.weight" in base and "transformer.wpe.weight" in _target:
        clone_positional_embedding(base, _target, snr_db=snr_db)

    # -------- per-layer cloning ---------------------------------------------
    max_layer = min(
        base_grouping["metadata"]["n_layers"],
        tgt_grouping ["metadata"]["n_layers"],
    )
    for idx in range(max_layer):

        # clone block LayerNorms (vectors only) ------------------------------
        b_norm = base_grouping ["layernorms"]["blocks"][idx]
        t_norm = tgt_grouping  ["layernorms"]["blocks"][idx]
        for key in ("norm_1_weight", "norm_1_bias", "norm_2_weight", "norm_2_bias"):
            if key in b_norm and key in t_norm:
                clone_and_replace_vector(base, _target, b_norm[key], t_norm[key], snr_db)

        # attention & MLP (matrix + bias) ------------------------------------
        b_head_size = base_grouping["metadata"]["head_size"]
        t_head_size = tgt_grouping ["metadata"]["head_size"]
        _clone_params_for_layer(
            idx, attn_params_map,
            base_grouping, tgt_grouping,
            base, _target,
            snr_db=snr_db,
            scale_q=t_head_size / b_head_size,
        )

        _clone_params_for_layer(
            idx, mlp_params_map,
            base_grouping, tgt_grouping,
            base, _target,
            snr_db=snr_db,
        )

    # -------- load back into nn.Module if requested -------------------------
    if retain_type and isinstance(target, torch.nn.Module):
        target.load_state_dict(_target)
        return target
    return _target
