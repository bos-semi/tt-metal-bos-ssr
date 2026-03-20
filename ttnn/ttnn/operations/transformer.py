# SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import ttnn

SDPAProgramConfig = ttnn._ttnn.operations.transformer.SDPAProgramConfig


def _golden_function(
    input_tensor: ttnn.Tensor,
    kv_input_tensor: Optional[ttnn.Tensor] = None,
    *,
    num_heads,
    num_kv_heads=None,
    transpose_key=True,
    **_,
):
    import torch

    if kv_input_tensor is not None:
        input_tensor = torch.cat([input_tensor, kv_input_tensor], dim=-1)

    if num_kv_heads is None:
        num_kv_heads = num_heads

    batch_size, sequence_size, hidden_size = input_tensor.shape
    # Subtract head sizes for key and value
    head_size = hidden_size // (num_heads + 2 * num_kv_heads)

    q_hidden = num_heads * head_size
    kv_hidden = 2 * num_kv_heads * head_size

    query_flat = input_tensor[..., :q_hidden]
    kv_flat = input_tensor[..., q_hidden : q_hidden + kv_hidden]

    # Reshape Q, K, V
    query = query_flat.reshape(batch_size, sequence_size, num_heads, head_size)
    kv = kv_flat.reshape(batch_size, sequence_size, 2 * num_kv_heads, head_size)

    key = kv[..., :num_kv_heads, :]
    value = kv[..., num_kv_heads:, :]

    # Permute to (batch, num_heads, seq_len, head_size)
    query = query.permute(0, 2, 1, 3).contiguous()
    key = key.permute(0, 2, 1, 3).contiguous()
    value = value.permute(0, 2, 1, 3).contiguous()

    if transpose_key:
        key = key.permute(0, 1, 3, 2).contiguous()

    return query, key, value


ttnn.attach_golden_function(
    ttnn.transformer.split_query_key_value_and_split_heads,
    golden_function=_golden_function,
)

ttnn.attach_golden_function(
    ttnn.experimental.split_query_key_value_and_split_heads,
    golden_function=_golden_function,
)


def _golden_function(input_tensor: ttnn.Tensor, *, head_size: int, attention_mask, **_):
    import torch

    if head_size is not None:
        scaler = 1 / (head_size**0.5)
    else:
        scaler = 1.0

    input_tensor = input_tensor * scaler

    if attention_mask is not None:
        input_tensor += attention_mask

    return torch.softmax(input_tensor, -1)


ttnn.attach_golden_function(
    ttnn.transformer.attention_softmax,
    golden_function=_golden_function,
)


ttnn.attach_golden_function(
    ttnn.transformer.attention_softmax_,
    golden_function=_golden_function,
)


def _golden_function(input_tensor: ttnn.Tensor, **_):
    import torch

    batch_size, num_heads, sequence_size, head_size = input_tensor.shape

    output_tensor = torch.permute(input_tensor, (0, 2, 1, 3)).contiguous().clone()
    output_tensor = (
        torch.reshape(output_tensor, (batch_size, sequence_size, num_heads * head_size)).contiguous().clone()
    )
    return output_tensor


ttnn.attach_golden_function(ttnn.transformer.concatenate_heads, golden_function=_golden_function)

ttnn.attach_golden_function(ttnn.experimental.concatenate_heads, golden_function=_golden_function)


def _golden_function(x, cos_cached, sin_cached, token_idx, **_):
    import torch

    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary_pos_emb(x, cos_cached, sin_cached, token_idx=0):
        cos = cos_cached[:, :, token_idx : token_idx + 1, ...]
        sin = sin_cached[:, :, token_idx : token_idx + 1, ...]
        x_embed = (x * cos) + (rotate_half(x) * sin)
        return x_embed

    pt_out = apply_rotary_pos_emb(x, cos_cached, sin_cached, token_idx)
    return pt_out


ttnn.attach_golden_function(ttnn.experimental.rotary_embedding, golden_function=_golden_function)


DEFAULT_WEIGHT_HASH_CONFIG = {
    "step_x": 100,
    "step_y": 100,
    "dtype": ttnn.bfloat16,
    "layout": ttnn.ROW_MAJOR_LAYOUT,
    "memory_config": ttnn.L1_MEMORY_CONFIG,
}


@ttnn.register_python_operation(name="ttnn.transformer.create_bilinear_hash")
def create_bilinear_hash(
    device,
    step_x=100,
    step_y=100,
    dtype=ttnn.bfloat16,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
):
    """
    Create a bilinear interpolation weight lookup table (hash) for 2D coordinates.

    The table precomputes bilinear interpolation weights for a uniform grid
    spanning [0, 1] in both x and y directions. Each grid cell stores the
    four bilinear weights corresponding to its corners:
        - w1: top-left
        - w2: top-right
        - w3: bottom-left
        - w4: bottom-right

    Args:
        device (ttnn.Device): Target device to allocate the hash table on.
        step_x (int, optional): Number of discretization steps along the x-axis.
            Defines resolution of the grid. Default is 100.
        step_y (int, optional): Number of discretization steps along the y-axis.
            Defines resolution of the grid. Default is 100.
        dtype (ttnn.dtype, optional): Data type of the tensor (e.g., ttnn.bfloat16 or ttnn.float32).
            Default is ttnn.bfloat16.
        layout (ttnn.Layout, optional): Tensor layout (e.g., ROW_MAJOR_LAYOUT or TILE_LAYOUT).
            Default is ROW_MAJOR_LAYOUT.
        memory_config (ttnn.MemoryConfig, optional): Device memory configuration to use
            (e.g., DRAM_MEMORY_CONFIG or L1_MEMORY_CONFIG). Default is DRAM.

    Returns:
        ttnn.Tensor:
            A tensor of shape (step_x, step_y, 4) containing the precomputed bilinear weights,
            stored on the given device with the specified dtype, layout, and memory configuration.
    """
    import torch

    # Coordinate grid in [0,1]
    x = torch.arange(0, step_x, dtype=torch.float32)
    y = torch.arange(0, step_y, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")
    grid_x = grid_x / (step_x - 1)
    grid_y = grid_y / (step_y - 1)

    # Bilinear weights (vectorized)
    dx, dy = grid_x, grid_y
    dxdy = dx * dy

    w1 = 1 - dx - dy + dxdy  # top-left
    w2 = dy - dxdy  # top-right
    w3 = dx - dxdy  # bottom-left
    w4 = dxdy  # bottom-right

    weight_hash = torch.stack((w1, w2, w3, w4), dim=-1).reshape(1, -1)  # (1, step_x * step_y * 4)

    # Convert to TTNN tensor
    weight_hash_tt = ttnn.from_torch(
        weight_hash,
        device=device,
        dtype=dtype,
        layout=layout,
        memory_config=memory_config,
    )
    weight_hash_tt = ttnn.reallocate(weight_hash_tt)

    return weight_hash_tt


@ttnn.register_python_operation(name="ttnn.transformer.BilinearWeightHashConfig")
def BilinearWeightHashConfig(
    step_x=1_000, step_y=1_000, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
):
    """
    Create a configuration dictionary for constructing a bilinear weight hash table.

    This is a convenience wrapper to standardize the parameters required
    for building a bilinear interpolation lookup table (via
    `ttnn.transformer.create_bilinear_hash`). It allows easy reuse across test
    cases and function calls.

    Args:
        step_x (int, optional):
            Number of discretization steps along the x-axis.
            Defines the resolution of the hash grid. Default is 100.
        step_y (int, optional):
            Number of discretization steps along the y-axis.
            Defines the resolution of the hash grid. Default is 100.
        dtype (ttnn.dtype, optional):
            Data type to use for the hash table (e.g., ttnn.bfloat16 or ttnn.float32).
            Default is ttnn.bfloat16.
        layout (ttnn.Layout, optional):
            Memory layout of the tensor (ROW_MAJOR_LAYOUT or TILE_LAYOUT).
            Default is ROW_MAJOR_LAYOUT.
        memory_config (ttnn.MemoryConfig, optional):
            Memory configuration specifying where the hash table is allocated
            (e.g., DRAM_MEMORY_CONFIG or L1_MEMORY_CONFIG).
            Default is DRAM.

    Returns:
        dict:
            A dictionary containing the configuration fields:
            {
                "step_x": int,
                "step_y": int,
                "dtype": ttnn.dtype,
                "layout": ttnn.Layout,
                "memory_config": ttnn.MemoryConfig,
            }

    Example:
        >>> config = ttnn.BilinearWeightHashConfig(step_x=256, step_y=256, memory_config=ttnn.L1_MEMORY_CONFIG)
        >>> bilinear_hash = ttnn.transformer.create_bilinear_hash(device, **config)
    """
    return {
        "step_x": step_x,
        "step_y": step_y,
        "dtype": dtype,
        "layout": layout,
        "memory_config": memory_config,
    }


__all__ = []
