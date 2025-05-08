import torch
import math
from typing import Tuple

def _repeat_and_crop(
    W: torch.Tensor,
    repeats: Tuple[int, int],
    out_shape: Tuple[int, int],
) -> torch.Tensor:
    """
    Repeat a (row, col) block pattern and then crop back to out_shape.
    """
    r_rows, r_cols = repeats
    W_rep = W.repeat(r_rows, r_cols)          # overshoot
    return W_rep[: out_shape[0], : out_shape[1]].clone()   # crop
# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
import math
import torch
from typing import Tuple

def _repeat_and_crop(
    W: torch.Tensor,
    repeats: Tuple[int, int],
    out_shape: Tuple[int, int],
) -> torch.Tensor:
    """Repeat `W` by `repeats` and crop to `out_shape`."""
    r_rows, r_cols = repeats
    return W.repeat(r_rows, r_cols)[: out_shape[0], : out_shape[1]].clone()


# --------------------------------------------------------------------------- #
# 1. Matrix cloning  (supports fractional factors)
# --------------------------------------------------------------------------- #
def clone_and_replace_matrix(
    base_sd: dict,
    target_sd: dict,
    bkey: str,
    tkey: str,
    snr_db: float | None = None,
):
    """
    Function‑preserving expansion for HyperCloning (Samragh et al., 2024).

    Case‑1  rows ×N, cols unchanged      – output expansion  
    Case‑2  cols ×N, rows unchanged      – input  expansion  
    Case‑3  rows ×N and cols ×N          – both sides
    """
    W_src        = base_sd[bkey]
    new_rows, new_cols = target_sd[tkey].shape
    old_rows, old_cols = W_src.shape

    # ------------------------------------------------------------------ utils
    def _noise(w):
        return torch.zeros_like(w) if snr_db is None else get_noise_with_snr(w, snr_db)

    with torch.no_grad():

        # ------------------------------ CASE 2  (column – input expansion) ---
        if new_rows == old_rows and new_cols > old_cols:
            col_ratio        = new_cols / old_cols        # possibly fractional
            col_factor_int   = math.ceil(col_ratio)
            print(f"[hyperclone] Expanding columns (×{col_ratio:.3g}) : {bkey}")

            scaled_src       = W_src / col_ratio          # scale by *exact* ratio
            blocks           = []
            for i in range(col_factor_int):
                offset = _noise(scaled_src)
                blocks.append(scaled_src + offset if i % 2 == 0 else scaled_src - offset)
            expanded         = torch.cat(blocks, dim=1)[:, : new_cols]    # crop back
            target_sd[tkey]  = expanded.to(W_src.device)
            return

        # ------------------------------ CASE 1  (row – output expansion) ----
        if new_cols == old_cols and new_rows > old_rows:
            row_ratio        = new_rows / old_rows
            row_factor_int   = math.ceil(row_ratio)
            print(f"[hyperclone] Expanding rows (×{row_ratio:.3g}) : {bkey}")

            expanded         = (
                W_src.repeat(row_factor_int, 1)[: new_rows, :].clone()
            )
            target_sd[tkey]  = expanded.to(W_src.device)
            return

        # ------------------------------ CASE 3  (both sides) ----------------
        if new_rows > old_rows and new_cols > old_cols:
            row_ratio      = new_rows / old_rows
            col_ratio      = new_cols / old_cols
            row_factor_int = math.ceil(row_ratio)
            col_factor_int = math.ceil(col_ratio)
            print(
                f"[hyperclone] Expanding rows & cols (×{row_ratio:.3g}×{col_ratio:.3g}) : {bkey}"
            )

            scaled_src   = W_src / col_ratio                            # scale once
            col_blocks   = []
            for i in range(col_factor_int):
                offset = _noise(scaled_src)
                col_blocks.append(
                    scaled_src + offset if i % 2 == 0 else scaled_src - offset
                )
            big_block    = torch.cat(col_blocks, dim=1)
            expanded     = _repeat_and_crop(
                big_block, (row_factor_int, 1), (new_rows, new_cols)
            )
            target_sd[tkey] = expanded.to(W_src.device)
            return

        # --------------------------------------------------------------------
        raise ValueError(
            f"{bkey}->{tkey}: unsupported resize {old_rows}×{old_cols} → {new_rows}×{new_cols}"
        )


# --------------------------------------------------------------------------- #
# 2. Vector cloning  (fractional repeat‑and‑crop)
# --------------------------------------------------------------------------- #
def clone_and_replace_vector(
    base_sd: dict,
    target_sd: dict,
    bkey: str,
    tkey: str,
    snr_db: float | None = None,
    **kwargs,
) -> None:
    if bkey not in base_sd or tkey not in target_sd:
        return

    v_src      = base_sd[bkey]
    new_len    = target_sd[tkey].shape[0]
    old_len    = v_src.shape[0]

    if new_len == old_len:
        target_sd[tkey] = v_src.clone()
        return

    factor_int = math.ceil(new_len / old_len)
    v_rep      = v_src.repeat(factor_int)[: new_len]

    if snr_db is not None:
        v_rep = v_rep + get_noise_with_snr(v_rep, snr_db)

    target_sd[tkey] = v_rep.to(v_src.device)


# --------------------------------------------------------------------------- #
# 3. Positional embedding  (fractional repeat‑and‑crop)
# --------------------------------------------------------------------------- #
def clone_positional_embedding(
    base_sd: dict,
    target_sd: dict,
    bkey: str = "transformer.wpe.weight",
    tkey: str = "transformer.wpe.weight",
    snr_db: float | None = None,
    **kwargs,
) -> None:
    if bkey not in base_sd or tkey not in target_sd:
        return

    src = base_sd[bkey]
    dst = target_sd[tkey]
    # same sequence length
    assert src.shape[0] == dst.shape[0], "block_size must match for wpe"

    col_ratio    = dst.shape[1] / src.shape[1]
    if col_ratio <= 1.0:
        target_sd[tkey] = src.clone()
        return

    col_factor_int = math.ceil(col_ratio)
    pe_rep         = src.repeat(1, col_factor_int)[:, : dst.shape[1]]

    if snr_db is not None:
        pe_rep = pe_rep + get_noise_with_snr(pe_rep, snr_db)

    target_sd[tkey] = pe_rep.to(src.device)


def scale_linear_layer(layer: torch.nn.Linear, scaler: float):
    """
    Scales the parameters of 'layer' so that its output is multiplied by 'scaler'.

    Arguments:
        layer:
            Linear layer to be scaled.
        scaler:
            Value to multiply the layer output.

    Returns:
        None.
    """
    layer.weight.data *= scaler
    if layer.bias is not None:
        layer.bias.data *= scaler


def get_noise_with_snr(weight: torch.tensor, snr_db: float):
    """
    Gaussian noise to be added to 'weight' so that the signal-to-noise
    ratio becomes 'snr_db'.

    Arguments:
        weight:
            Signal tensor.
        snr_db:
            Signal-to-noise ratio in decibels.

    Returns:
        Noise tensor.
    """
    signal_power = torch.mean(weight**2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = torch.randn_like(weight)
    current_noise_power = torch.mean(noise**2)
    noise = noise * torch.sqrt(noise_power / current_noise_power)
    return noise.to(weight.dtype)


def add_noise(weight, block_shape, snr_db):
    """
    Repeatedly adds and subtracts noise to 'block_shape' blocks within 'weight'.

    The noise is applied in alternating blocks of 'block_shape'.
    Below are several illustrations:

    Examples 1 & 2, even repetition of columns:
    +-------+-------+        +-------+-------+
    |   W   |   W   |        | W+N1  | W-N1  |
    +-------+-------+   -->  +-------+-------+
    |   W   |   W   |        | W+N2  | W-N2  |
    +-------+-------+        +-------+-------+

    +-------+-------+-------+-------+        +-------+-------+-------+-------+
    |   W   |   W   |   W   |   W   |        | W+N1  | W-N1  | W+N2  | W-N2  |
    +-------+-------+-------+-------+   -->  +-------+-------+-------+-------+
    |   W   |   W   |   W   |   W   |        | W+N3  | W-N3  | W+N4  | W-N4  |
    +-------+-------+-------+-------+        +-------+-------+-------+-------+

    Example 3, odd repetition of columns:
    +-------+-------+-------+        +-------+-------+-------+
    |   W   |   W   |   W   |        | W+N1  | W-N1  |   W   |
    +-------+-------+-------+   -->  +-------+-------+-------+
    |   W   |   W   |   W   |        | W+N2  | W-N2  |   W   |
    +-------+-------+-------+        +-------+-------+-------+

    Arguments:
        weight:
            Signal tensor.
        block_shape:
            Shape of the block to which noise is added or subtracted.
        snr_db:
            Signal-to-noise ratio in decibels.

    Returns:
        Noisy weight.
    """
    assert weight.shape[0] % block_shape[0] == 0
    assert weight.shape[1] % block_shape[1] == 0
    n_repeat_0 = weight.shape[0] // block_shape[0]
    n_repeat_1 = weight.shape[1] // block_shape[1]
    if weight.ndim == 2:
        for n0 in range(n_repeat_0):
            start0 = n0 * block_shape[0]
            end0 = start0 + block_shape[0]
            for n1 in range(n_repeat_1 // 2):
                start1 = 2 * n1 * block_shape[1]
                end1 = start1 + block_shape[1]
                start2 = (2 * n1 + 1) * block_shape[1]
                end2 = start2 + block_shape[1]
                noise = get_noise_with_snr(weight[start0:end0, start1:end1], snr_db)
                weight[start0:end0, start1:end1] += noise
                weight[start0:end0, start2:end2] -= noise
        return weight
    else:
        for n0 in range(weight.shape[0]):
            weight[n0] = add_noise(weight[n0], block_shape[1:], snr_db)
        return weight

global_params_map = {
    "embedding": clone_and_replace_matrix,
    "unembedding": clone_and_replace_matrix,
}
attn_params_map = {
    "attn_in": clone_and_replace_matrix, 
    "attn_in_bias": clone_and_replace_vector,
    "attn_out": clone_and_replace_matrix,
    "attn_out_bias": clone_and_replace_vector,
}
mlp_params_map = {
    "mlp_in": clone_and_replace_matrix,
    "mlp_in_bias": clone_and_replace_vector,
    "mlp_out": clone_and_replace_matrix,
    "mlp_out_bias": clone_and_replace_vector,
}