from typing import Tuple

import torch
import random
from collections import Counter
from saws.warmstart.common import get_gpt_grouping
from saws.warmstart.utils import _ddp_proof_deepcopy
from saws.warmstart.hyperclone_utils import get_noise_with_snr


def net2net(
        base: torch.nn.Module | dict,
        target: torch.nn.Module,
        base_config: dict | None = None,
        target_config: dict | None = None,
        retain_type: bool = True,
        snr_db: float = 0.01,
        **kwargs,
) -> torch.nn.Module | dict:
    """
    Initialise *target* with a function-preserving clone of *base* following
    net2net as described in bert2BERT (Chen et al., 2021).
    """

    assert base_config is not None or isinstance(base, torch.nn.Module), \
        "base_config must be provided if base is not a nn.Module"
    assert target_config is not None or isinstance(target, torch.nn.Module), \
        "target_config must be provided if target is not a nn.Module"

    if base_config is None:
        base_config = extract_config(base.module.config)
    if target_config is None:
        target_config = extract_config(target.module.config)

    # -------- state-dicts ----------------------------------------------------
    if isinstance(base, torch.nn.Module):
        base = base.state_dict()
    _target = _ddp_proof_deepcopy(target)

    base_grouping = get_gpt_grouping(base)
    tgt_grouping = get_gpt_grouping(_target)

    # -------- duplication indices --------------------------------------------
    index_order_global, occurrences_global, index_order_attention, attention_scaling = sample_index_order_attention(
        target_config["head_size"],
        target_config["n_head"],
        base_config["head_size"],
        base_config["n_head"])

    # -------- embedding -----------------------------------------------------
    target_embedding = tgt_grouping["embedding"]
    for key in target_embedding:
        target_matrix = _target[key].transpose(0, 1)
        base_matrix = base[key].transpose(0, 1)
        _target[key] = net2net_matrix(base_matrix, target_matrix, index_order_out=index_order_global,
                                      snr_db=snr_db).transpose(0, 1)

    # -------- positional embedding ------------------------------------------
    # check if this is correct - Does this even occur?
    if "transformer.wpe.weight" in base and "transformer.wpe.weight" in _target:
        base_matrix = base["transformer.wpe.weight"]
        target_matrix = _target["transformer.wpe.weight"]
        _target["transformer.wpe.weight"] = net2net_matrix(base_matrix, target_matrix,
                                                           index_order_out=index_order_global, snr_db=snr_db)

    # -------- per-layer warmstarting ----------------------------------------
    max_layer = min(
        base_grouping["metadata"]["n_layers"],
        tgt_grouping["metadata"]["n_layers"],
    )
    for idx in range(max_layer):
        # attention ----------------------------------------------------------
        net2net_att(base_grouping, tgt_grouping, base, _target, idx, index_order_global, index_order_attention,
                    occurrences_global, attention_scaling, snr_db=snr_db)

        # MLP ----------------------------------------------------------------
        net2net_att_mlp(base_grouping, tgt_grouping, base, _target, idx, index_order_global,
                        occurrences_global=occurrences_global, snr_db=snr_db)

        # warmstart block LayerNorms (vectors only) --------------------------
        net2net_att_ln(base_grouping, tgt_grouping, base, _target, idx, index_order_global)

    # -------- final LN ------------------------------------------------------
    for key in base_grouping["layernorms"]["final"]:
        vector = base[key]
        _target[key] = net2net_vector(vector, index_order_global).to(_target[key].device)

    # -------- unembedding ---------------------------------------------------
    target_embedding = tgt_grouping["unembedding"]
    for key in target_embedding:
        target_matrix = _target[key]
        base_matrix = base[key]
        _target[key] = net2net_matrix(base_matrix, target_matrix, index_order_in=index_order_global,
                                      scaling=occurrences_global, snr_db=snr_db)

    # -------- load back into nn.Module if requested -------------------------
    if retain_type and isinstance(target, torch.nn.Module):
        target.load_state_dict(_target)
        return target
    return _target


def sample_index_order_attention(
        target_d_head: int,
        target_n_heads: int,
        base_d_head: int,
        base_n_heads: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """

    """
    # sample how to duplicate the dimension for each head
    index_order = []
    index_order_attention = []
    attention_scaling = []
    for i in range(target_n_heads):

        if i >= base_n_heads:
            # pick a random head to duplicate
            random_head_index = random.randrange(0, base_n_heads) * base_d_head
            new_indices = list(range(random_head_index, random_head_index + base_d_head))
        else:
            random_head_index = i * base_d_head
            new_indices = list(range(random_head_index, random_head_index + base_d_head))

        if base_d_head < target_d_head:
            raise NotImplementedError("Currently only increasing the number of heads is supported.")
            new_indices.extend(random.choices(new_indices, k=(target_d_head - base_d_head)))

        index_order_attention.extend(new_indices * 3)
        attention_scaling.extend(
            [(target_d_head / base_d_head) ** 0.5] * target_d_head + [1.0] * 2 * target_d_head)

        index_order.extend(new_indices)

    # Count the number of duplicated indices
    counts = Counter(index_order)
    occurrences = [counts[element] for element in index_order]

    return torch.tensor(index_order), torch.tensor(occurrences), torch.tensor(index_order_attention), torch.tensor(
        attention_scaling)


def extract_config(config):
    return {
        "intermediate_size": config.intermediate_size,
        "d_model": config.n_embd,
        "n_head": config.n_head,
        "n_layer": config.n_layer,
        "block_size": config.block_size,
        "head_size": config.head_size,
    }


def net2net_att_ln(base_grouping, target_grouping, base, target, idx, index_order_global):
    for key in ["norm_1_bias", "norm_1_weight", "norm_2_bias", "norm_2_weight"]:
        vector = base[base_grouping["layernorms"]["blocks"][idx][key]]
        target_device = target[target_grouping["layernorms"]["blocks"][idx][key]]
        target[target_grouping["layernorms"]["blocks"][idx][key]] = net2net_vector(vector, index_order_global).to(
            target_device)


def net2net_att_mlp(base_grouping, target_grouping, base, target, idx, index_order_global, occurrences_global,
                    snr_db: float = 0.01):
    mlp_in_base = base[base_grouping["mlp_in"][idx]]
    mlp_in_bias_base = base[base_grouping["mlp_in_bias"][idx]]
    mlp_out_base = base[base_grouping["mlp_out"][idx]]
    mlp_out_bias_base = base[base_grouping["mlp_out_bias"][idx]]

    mlp_in_target = target[target_grouping["mlp_in"][idx]]
    mlp_out_target = target[target_grouping["mlp_out"][idx]]

    # generate random resampling
    index_order = list(range(mlp_in_base.size(0)))
    index_order.extend(random.choices(range(mlp_in_base.size(0)), k=mlp_in_target.size(0) - mlp_in_base.size(0)))
    counts = Counter(index_order)
    occurrences = torch.tensor([counts[element] for element in index_order])

    target[target_grouping["mlp_in"][idx]] = net2net_matrix(mlp_in_base, mlp_in_target, index_order_global,
                                                            index_order, scaling=occurrences_global, snr_db=snr_db)

    target_device = target[target_grouping["mlp_in_bias"][idx]].device
    target[target_grouping["mlp_in_bias"][idx]] = net2net_vector(mlp_in_bias_base, index_order).to(target_device)

    target[target_grouping["mlp_out"][idx]] = net2net_matrix(mlp_out_base, mlp_out_target, index_order,
                                                             index_order_global, scaling=occurrences, snr_db=snr_db)

    target_device = target[target_grouping["mlp_out_bias"][idx]]
    target[target_grouping["mlp_out_bias"][idx]] = net2net_vector(mlp_out_bias_base, index_order_global).to(
        target_device)


def net2net_att(base_grouping, tgt_grouping, base, _target, idx, index_order_global, index_order_attention,
                occurrences_global, attention_scaling=1., snr_db: float = 0.01):
    target_attn_in_matrix = _target[tgt_grouping["attn_in"][idx]]
    base_attn_in_matrix = base[base_grouping["attn_in"][idx]]
    _target[tgt_grouping["attn_in"][idx]] = net2net_matrix(base_attn_in_matrix, target_attn_in_matrix,
                                                           index_order_in=index_order_global,
                                                           index_order_out=index_order_attention,
                                                           scaling=occurrences_global, snr_db=snr_db)

    base_attn_in_bias = base[base_grouping["attn_in_bias"][idx]]
    target_device = _target[tgt_grouping["attn_in_bias"][idx]].device
    _target[tgt_grouping["attn_in_bias"][idx]] = net2net_vector(base_attn_in_bias,
                                                                index_order=index_order_attention).to(target_device)

    # Add attention scaling for increase in head size
    # _target[tgt_grouping["attn_in"][idx]] *= attention_scaling
    # _target[tgt_grouping["attn_in_bias"][idx]] *= attention_scaling

    # attention_out
    target_attn_out_matrix = _target.get(tgt_grouping["attn_out"][idx])
    base_attn_out_matrix = base.get(base_grouping["attn_out"][idx])
    net2net_matrix(
        base_attn_out_matrix, target_attn_out_matrix,
        index_order_in=index_order_global, index_order_out=index_order_global,
        scaling=occurrences_global, snr_db=snr_db)

    base_attn_out_bias = base.get(base_grouping["attn_out_bias"][idx])
    target_device = _target.get(tgt_grouping["attn_out_bias"][idx]).device
    _target[tgt_grouping["attn_out_bias"][idx]] = net2net_vector(base_attn_out_bias, index_order=index_order_global).to(
        target_device)


def net2net_matrix(base_matrix, target_matrix, index_order_in=None, index_order_out=None, scaling=None,
                   snr_db: float = 0.01):
    """
    Clone a matrix from the base model to the target model.
    """
    size_base = base_matrix.size()
    size_target = target_matrix.size()

    if scaling is None:
        scaling = 1.0
    else:
        # I pass the occurences of the index order as scaling so I still need to invert
        scaling = 1.0 / scaling.to(target_matrix.device)

    with torch.no_grad():  # Do we need this?
        # incoming
        if size_base[1] != size_target[1]:
            target_matrix[:size_base[0], :] = base_matrix[:, index_order_in].to(target_matrix.device) * scaling
        else:
            target_matrix[:size_base[0], :] = base_matrix.to(target_matrix.device)
        # outgoing
        if size_base[0] != size_target[0]:
            target_matrix = target_matrix[index_order_out, :]

        target_matrix += get_noise_with_snr(target_matrix, snr_db)

    return target_matrix


def net2net_vector(base_vector, index_order):
    """
    Clone a vector from the base model to the target model.
    """
    with torch.no_grad():
        target_vector = base_vector[index_order]
    return target_vector
