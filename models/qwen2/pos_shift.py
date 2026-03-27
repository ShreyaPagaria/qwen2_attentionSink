# attention_sinks/models/qwen2/pos_shift.py
#
# Ported from the upstream Mistral pos_shift (which uses the same GQA / RoPE
# pattern as Qwen2) and adapted for the Qwen2Attention forward signature
# present in transformers >= 4.37.
#
# Key differences vs the old Qwen1 implementation in attention_sinks:
#   * Qwen2 is a first-class transformers model (no trust_remote_code).
#   * It uses num_key_value_heads / GQA (like Mistral).
#   * past_key_values is now a transformers Cache object; we access
#     .key_cache / .value_cache directly and bypass the default update()
#     so we can do our own sink-aware KV eviction.
#   * position_ids must be remapped so that sink tokens stay at positions
#     0..sink_size-1 and the sliding window uses positions that match
#     the actual sequence length seen by RoPE – exactly as the upstream
#     Mistral port does it.

import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers.models.qwen2.modeling_qwen2 import (
    apply_rotary_pos_emb,
    repeat_kv,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate every other element pair (used by RoPE)."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_single(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to a single tensor (either q or k)."""
    # cos/sin: [seq_len, head_dim] -> index by position_ids -> [bs, 1, seq, head_dim]
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


# ---------------------------------------------------------------------------
# Sink-aware KV cache helper
# ---------------------------------------------------------------------------

class Qwen2AttentionSinkCache:
    """
    Minimal stateful cache that implements the attention-sink eviction policy.
    Keeps:
      - the first `sink_size` token KV pairs (attention sinks)
      - a sliding window of the most recent `window_size` token KV pairs

    This is stored as plain tensors (one per layer) and is passed around as
    past_key_values in the attention forward call.
    """

    def __init__(self, sink_size: int, window_size: int, num_layers: int):
        self.sink_size = sink_size
        self.window_size = window_size
        self.num_layers = num_layers
        # key_cache[layer] = Tensor[bs, heads, seq, head_dim]  or None
        self.key_cache: List[Optional[torch.Tensor]] = [None] * num_layers
        self.value_cache: List[Optional[torch.Tensor]] = [None] * num_layers

    def update(
        self,
        layer_idx: int,
        key_states: torch.Tensor,   # [bs, kv_heads, 1, head_dim]
        value_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append new KV states and return the full (possibly evicted) cache."""
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat(
                [self.key_cache[layer_idx], key_states], dim=2
            )
            self.value_cache[layer_idx] = torch.cat(
                [self.value_cache[layer_idx], value_states], dim=2
            )

        # Evict: keep sinks + tail window
        total = self.key_cache[layer_idx].shape[2]
        max_kept = self.sink_size + self.window_size
        if total > max_kept:
            sink_k = self.key_cache[layer_idx][:, :, : self.sink_size, :]
            sink_v = self.value_cache[layer_idx][:, :, : self.sink_size, :]
            tail_k = self.key_cache[layer_idx][:, :, -self.window_size :, :]
            tail_v = self.value_cache[layer_idx][:, :, -self.window_size :, :]
            self.key_cache[layer_idx] = torch.cat([sink_k, tail_k], dim=2)
            self.value_cache[layer_idx] = torch.cat([sink_v, tail_v], dim=2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self.key_cache[layer_idx] is None:
            return 0
        return self.key_cache[layer_idx].shape[2]


# ---------------------------------------------------------------------------
# Patched attention forward
# ---------------------------------------------------------------------------

def qwen2_pos_shift_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional["Qwen2AttentionSinkCache"] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

    bsz, q_len, _ = hidden_states.size()

    # ── Project Q / K / V ──────────────────────────────────────────────────
    if hasattr(self, "q_proj"):
        query_states = self.q_proj(hidden_states)
        key_states   = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
    else:
        # Some versions use a combined qkv_proj
        qkv = self.c_attn(hidden_states)
        query_states, key_states, value_states = qkv.split(
            [
                self.num_heads * self.head_dim,
                self.num_key_value_heads * self.head_dim,
                self.num_key_value_heads * self.head_dim,
            ],
            dim=-1,
        )

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states   = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    # ── RoPE ───────────────────────────────────────────────────────────────
    # We re-derive position_ids so RoPE sees globally-correct positions even
    # after sink eviction.  The current token is at absolute position:
    #   past_len + 0..q_len-1
    # We pass those absolute ids through the rotary embedding and then
    # immediately look them up (the cos/sin tables are indexed by position).

    if past_key_values is not None and isinstance(past_key_values, Qwen2AttentionSinkCache):
        past_len = past_key_values.get_seq_length(self.layer_idx)
    else:
        past_len = 0

    # Build absolute position ids for the current query tokens
    abs_position_ids = torch.arange(
        past_len, past_len + q_len, device=hidden_states.device
    ).unsqueeze(0)  # [1, q_len]

    # Fetch cos/sin from the model's rotary embedding
    # position_embeddings may be pre-computed; if so they cover abs positions.
    if position_embeddings is not None:
        cos, sin = position_embeddings
        # position_embeddings are indexed [bs, seq, dim]; we need [seq_len, dim]
        # for apply_rotary_pos_emb_single
        if cos.dim() == 3:
            cos = cos.squeeze(0)
            sin = sin.squeeze(0)
    else:
        # Fall back: compute directly
        cos, sin = self.rotary_emb(value_states, seq_len=past_len + q_len)
        if cos.dim() == 4:
            cos = cos.squeeze(0).squeeze(0)
            sin = sin.squeeze(0).squeeze(0)

    # Apply to query (absolute positions)
    query_states = apply_rotary_pos_emb_single(
        query_states, cos, sin, abs_position_ids
    )

    # ── Update sink cache ──────────────────────────────────────────────────
    if isinstance(past_key_values, Qwen2AttentionSinkCache):
        # Apply RoPE to key with abs positions *before* caching
        key_states_rope = apply_rotary_pos_emb_single(
            key_states, cos, sin, abs_position_ids
        )
        key_states, value_states = past_key_values.update(
            self.layer_idx, key_states_rope, value_states
        )

        # Build position ids for the cached keys so we can compute a
        # consistent attention mask.  Sink tokens: 0..sink_size-1,
        # window tokens: abs positions of the kept tail.
        cache_len = key_states.shape[2]
        sink_size = past_key_values.sink_size
        # position ids for attention are just 0..cache_len-1
        key_position_ids = torch.arange(cache_len, device=hidden_states.device).unsqueeze(0)
    else:
        # Plain transformers path (no sinks) – still need RoPE on keys
        key_states = apply_rotary_pos_emb_single(
            key_states, cos, sin, abs_position_ids
        )
        cache_len = key_states.shape[2]
        key_position_ids = None

    # ── GQA expand ─────────────────────────────────────────────────────────
    key_states   = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)

    # ── Attention weights ───────────────────────────────────────────────────
    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

    if attention_mask is not None:
        # attention_mask from the model is [bs, 1, q_len, full_seq_len].
        # Our cache may be shorter; slice to match.
        attn_weights = attn_weights + attention_mask[:, :, :, : cache_len]

    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)

    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
    attn_output = self.o_proj(attn_output)

    return (
        attn_output,
        attn_weights if output_attentions else None,
        past_key_values,
    )