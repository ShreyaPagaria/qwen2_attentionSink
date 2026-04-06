from __future__ import annotations

from typing import Optional, Tuple, Any

import torch


def get_cache_seq_len(past_key_values: Any) -> int:
    """
    Return cache sequence length for:
      1. custom Qwen2AttentionSinkCache
      2. tuple/list-style HF caches
      3. None
    """
    if past_key_values is None:
        return 0

    if hasattr(past_key_values, "get_seq_length"):
        return past_key_values.get_seq_length()

    if isinstance(past_key_values, (tuple, list)) and len(past_key_values) > 0:
        first_layer = past_key_values[0]
        if isinstance(first_layer, (tuple, list)) and len(first_layer) >= 2:
            key_tensor = first_layer[0]
            if key_tensor.dim() == 4:
                # [bs, heads, seq, head_dim]
                return key_tensor.size(2)

    raise TypeError(f"Unsupported past_key_values type: {type(past_key_values)}")


def truncate_tuple_kv_cache(
    past_key_values: Optional[Tuple],
    window_size: int,
) -> Optional[Tuple]:
    """
    For plain HF tuple/list KV cache:
    keep only the last `window_size` tokens.

    Expected key/value shape: [bs, heads, seq, head_dim]
    """
    if past_key_values is None:
        return None

    new_past = []
    for layer in past_key_values:
        key_states, value_states = layer[:2]
        key_states = key_states[:, :, -window_size:, :]
        value_states = value_states[:, :, -window_size:, :]
        if len(layer) > 2:
            new_layer = (key_states, value_states, *layer[2:])
        else:
            new_layer = (key_states, value_states)
        new_past.append(new_layer)

    return tuple(new_past)


def truncate_dynamic_cache(cache, window_size: int):
    """
    Truncate a DynamicCache to keep only the last `window_size` tokens.
    Modifies the cache in place.
    """
    for layer in cache.layers:
        if layer.get_seq_length() > window_size:
            layer.crop(window_size)


def crop_attention_mask(attention_mask: torch.Tensor, target_len: int) -> torch.Tensor:
    """
    Keep only the last `target_len` positions in the 1D decoder attention mask.
    attention_mask shape: [bs, seq]
    """
    if attention_mask.size(-1) <= target_len:
        return attention_mask
    return attention_mask[:, -target_len:]


def append_one_to_attention_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Append one valid token position to attention mask.
    """
    return torch.cat(
        [attention_mask, attention_mask.new_ones((attention_mask.size(0), 1))],
        dim=-1,
    )