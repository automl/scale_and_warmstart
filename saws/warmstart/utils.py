from copy import deepcopy
from pathlib import Path
import re
import torch


def split_architecture(keys):
    """Splits the architecture keys into layers and organizes them.

    NOTE: Designed to handle `saws.model.GPT_Scales` only for now.
    TODO: Extend for more architecture classes; can we generalize?

    Args:
        keys: A list of architecture keys.

    Returns:
        A dictionary where the keys are layer indices and the values are lists of
        parameter names within that layer.
    """

    pattern = r"^(lm_head|transformer\.ln_f|transformer\.wte|transformer\.h\.(\d+)\.(.+))\.([a-z0-9_]+)$"
    layers = {}

    for key in keys:
        match = re.match(pattern, key)
        if match:
            layer_name, layer_index, layer_type, param_type = match.groups()
            if layer_index:
                layer_key = f"transformer.h.{layer_index}"
                if layer_type:
                    layer_key += f".{layer_type}"
                if layer_type:
                    layer_key += f".{param_type}"
                layers.setdefault(layer_key, []).append(key)
            else:
                layers.setdefault(layer_name, []).append(key)

    return layers


def _pad_tensors_to_zeros(base: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Pads the base tensor with zeros to match the shape of the target tensor.
    
    Args:
        base: The tensor to be padded.
        target: The tensor to match the shape of.

    Returns:
        The padded tensor.
    """
    assert len(base.shape) == len(target.shape), "Tensors must have the same number of dimensions."

    if base.shape == target.shape:
        # copies the base model weights to the target model as the sizes are the same
        return base

    assert all(t >= b for t, b in zip(target.shape, base.shape)), \
        "The target tensor must be greater or equal to the base tensor for every dimension."

    # create a target-sized tensor with 0s
    target = torch.zeros_like(target)
    # add the base matrix to the target matrix from the top-left corner
    ## the below operation is equivalent to:- target[:base.shape[0], :base.shape[1]] = base
    ## but generalized for n-dimensional tensors
    target[tuple(slice(0, dim) for dim in base.shape)] = base
    return target


def pad_zeros_model(
    base: torch.nn.Module | dict,
    target: torch.nn.Module | dict,
    **kwargs,
) -> torch.nn.Module | dict:
    """ Pads the base model with zeros to match the shape of the target model.

    Args:
        base: The base model.
        target: The target model.

    Returns:
        The padded base model.
    """
    if isinstance(base, torch.nn.Module):
        base = base.state_dict()
    _target = deepcopy(target)
    if isinstance(target, torch.nn.Module):
        _target = target.state_dict()

    assert sorted(base.keys()) == sorted(_target.keys()), \
        "The keys of the base and target models must match."

    for k in _target.keys():
        _target[k] = _pad_tensors_to_zeros(base[k], _target[k])

    if isinstance(target, torch.nn.Module):
        target.load_state_dict(_target)
    else:
        target = _target
    return target
