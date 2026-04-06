# # inject_qwen2.py
# #
# # Run this ONCE at the top of any script (or in the benchmark runner) before
# # importing attention_sinks.  It:
# #
# #   1. Registers Qwen2ForCausalLM / Qwen2Model in attention_sinks' auto-map.
# #   2. Replaces every Qwen2Attention.forward with the sink-aware version.
# #   3. Wires up Qwen2AttentionSinkCache so it flows through past_key_values.
# #
# # The old `Qwen` (v1) in attention_sinks used trust_remote_code and a very
# # different attention implementation.  Qwen2.5 is a native transformers model
# # (model_type = "qwen2") so we cannot reuse those hooks.

# import types
# from typing import Optional

# import torch
# from transformers import AutoConfig
# from transformers.models.qwen2 import modeling_qwen2
# from transformers.models.qwen2.modeling_qwen2 import (
#     Qwen2Attention,
#     Qwen2ForCausalLM,
#     Qwen2Model,
# )

# from models.qwen2.pos_shift import (
#     Qwen2AttentionSinkCache,
#     qwen2_pos_shift_attention_forward,
# )


# # ---------------------------------------------------------------------------
# # 1. Register Qwen2 in attention_sinks' AutoModel routing
# # ---------------------------------------------------------------------------
# def _register_qwen2_in_attention_sinks():
#     """
#     attention_sinks.AutoModelForCausalLM uses an internal registry that maps
#     model_type -> (SinksModelClass, OriginalModelClass).  We add 'qwen2' there.
#     """
#     try:
#         import attention_sinks
#         from attention_sinks.auto import AutoModelForCausalLM as SinksAuto

#         # The registry is a dict on the class
#         registry = getattr(SinksAuto, "_model_type_to_module", None)
#         if registry is not None and "qwen2" not in registry:
#             registry["qwen2"] = (Qwen2ForCausalLM, Qwen2ForCausalLM)
#             print("[inject_qwen2] Registered qwen2 in attention_sinks AutoModel registry.")
#     except Exception as e:
#         print(f"[inject_qwen2] Could not register in AutoModel registry: {e}")
#         print("  → You can still use patch_qwen2_model() directly.")


# # ---------------------------------------------------------------------------
# # 2. Monkey-patch Qwen2Attention.forward
# # ---------------------------------------------------------------------------
# def _patch_attention_class():
#     """
#     Replace Qwen2Attention.forward with the sink-aware version for all
#     subsequently constructed models.
#     """
#     Qwen2Attention.forward = qwen2_pos_shift_attention_forward
#     print("[inject_qwen2] Patched Qwen2Attention.forward → sink-aware version.")


# # ---------------------------------------------------------------------------
# # 3. Patch an already-loaded model instance
# # ---------------------------------------------------------------------------
# def patch_qwen2_model(
#     model: Qwen2ForCausalLM,
#     sink_size: int = 4,
#     window_size: int = 1020,
# ) -> "Qwen2ForCausalLMWithSinks":
#     """
#     Given a model loaded with plain transformers, inject sink-aware attention
#     into every layer and return a thin wrapper that exposes a compatible
#     generate() / forward() interface.

#     Usage
#     -----
#     from transformers import AutoModelForCausalLM
#     model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", ...)
#     model = patch_qwen2_model(model, sink_size=4, window_size=1020)
#     """
#     num_layers = model.config.num_hidden_layers

#     # Replace forward on every attention module instance
#     for layer in model.model.layers:
#         attn = layer.self_attn
#         attn.forward = types.MethodType(qwen2_pos_shift_attention_forward, attn)

#     # Attach sink cache factory
#     model._sink_size   = sink_size
#     model._window_size = window_size
#     model._num_layers  = num_layers

#     def make_sink_cache(self) -> Qwen2AttentionSinkCache:
#         return Qwen2AttentionSinkCache(
#             sink_size=self._sink_size,
#             window_size=self._window_size,
#             num_layers=self._num_layers,
#         )

#     model.make_sink_cache = types.MethodType(make_sink_cache, model)
#     print(
#         f"[inject_qwen2] Patched model with sink_size={sink_size}, "
#         f"window_size={window_size}."
#     )
#     return model


# # ---------------------------------------------------------------------------
# # 4. One-shot setup: call this at the top of your benchmark / script
# # ---------------------------------------------------------------------------
# def setup():
#     _patch_attention_class()
#     _register_qwen2_in_attention_sinks()


# # Auto-run on import
# # setup()
# inject_qwen2.py
#
# Qwen2 attention-sinks integration:
#   1. Optionally registers Qwen2 in attention_sinks' auto registry
#   2. Patches Qwen2Attention.forward only when setup() is called
#   3. Patches an already loaded model so every layer uses the sink-aware forward
#
# IMPORTANT:
#   - Do NOT auto-run setup() on import
#   - Only call setup() for --mode attention_sinks

# import types

# from transformers.models.qwen2.modeling_qwen2 import (
#     Qwen2Attention,
#     Qwen2ForCausalLM,
# )

# from models.qwen2.pos_shift import (
#     Qwen2AttentionSinkCache,
#     qwen2_pos_shift_attention_forward,
# )


# def _register_qwen2_in_attention_sinks():
#     """
#     Register qwen2 in attention_sinks' internal model registry if available.
#     Safe to skip if the package layout differs.
#     """
#     try:
#         from attention_sinks.auto import AutoModelForCausalLM as SinksAuto

#         registry = getattr(SinksAuto, "_model_type_to_module", None)
#         if registry is not None and "qwen2" not in registry:
#             registry["qwen2"] = (Qwen2ForCausalLM, Qwen2ForCausalLM)
#             print("[inject_qwen2] Registered qwen2 in attention_sinks AutoModel registry.")
#     except Exception as e:
#         print(f"[inject_qwen2] Registry registration skipped: {e}")


# def _patch_attention_class():
#     """
#     Patch the Qwen2Attention class so newly created models use the sink-aware forward.
#     """
#     Qwen2Attention.forward = qwen2_pos_shift_attention_forward
#     print("[inject_qwen2] Patched Qwen2Attention.forward.")


# def patch_qwen2_model(
#     model: Qwen2ForCausalLM,
#     sink_size: int = 4,
#     window_size: int = 1020,
# ) -> Qwen2ForCausalLM:
#     """
#     Patch every loaded attention module instance and attach a sink-cache factory.
#     """
#     num_layers = model.config.num_hidden_layers

#     for layer in model.model.layers:
#         attn = layer.self_attn
#         attn.forward = types.MethodType(qwen2_pos_shift_attention_forward, attn)

#     model._sink_size = sink_size
#     model._window_size = window_size
#     model._num_layers = num_layers

#     def make_sink_cache(self) -> Qwen2AttentionSinkCache:
#         return Qwen2AttentionSinkCache(
#             sink_size=self._sink_size,
#             window_size=self._window_size,
#             num_layers=self._num_layers,
#         )

#     model.make_sink_cache = types.MethodType(make_sink_cache, model)

#     print(
#         f"[inject_qwen2] Patched model with sink_size={sink_size}, "
#         f"window_size={window_size}, num_layers={num_layers}."
#     )
#     return model


# def setup():
#     """
#     Call this only for attention_sinks mode, before model creation.
#     """
#     _patch_attention_class()
#     _register_qwen2_in_attention_sinks()

# inject_qwen2.py

import types

from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Attention,
    Qwen2ForCausalLM,
)

from models.qwen2.pos_shift import (
    Qwen2AttentionSinkCache,
    qwen2_pos_shift_attention_forward,
)


def _register_qwen2_in_attention_sinks():
    try:
        from attention_sinks.auto import AutoModelForCausalLM as SinksAuto

        registry = getattr(SinksAuto, "_model_type_to_module", None)
        if registry is not None and "qwen2" not in registry:
            registry["qwen2"] = (Qwen2ForCausalLM, Qwen2ForCausalLM)
            print("[inject_qwen2] Registered qwen2 in attention_sinks AutoModel registry.")
    except Exception as e:
        print(f"[inject_qwen2] Registry registration skipped: {e}")


def _patch_attention_class():
    Qwen2Attention.forward = qwen2_pos_shift_attention_forward
    print("[inject_qwen2] Patched Qwen2Attention.forward.")


def patch_qwen2_model(
    model: Qwen2ForCausalLM,
    sink_size: int = 4,
    window_size: int = 1020,
) -> Qwen2ForCausalLM:
    num_layers = model.config.num_hidden_layers

    # Qwen2 keeps rotary embedding on the model, not on each attention module.
    shared_rotary = getattr(model.model, "rotary_emb", None)
    if shared_rotary is None:
        raise AttributeError(
            "model.model.rotary_emb not found. This transformers/Qwen2 build "
            "is not compatible with the current patch."
        )

    for layer in model.model.layers:
        attn = layer.self_attn
        attn.forward = types.MethodType(qwen2_pos_shift_attention_forward, attn)

        # Make the shared rotary module accessible from the patched attention.
        attn.rotary_emb = shared_rotary

    model._sink_size = sink_size
    model._window_size = window_size
    model._num_layers = num_layers

    def make_sink_cache(self) -> Qwen2AttentionSinkCache:
        return Qwen2AttentionSinkCache(
            sink_size=self._sink_size,
            window_size=self._window_size,
            num_layers=self._num_layers,
        )

    model.make_sink_cache = types.MethodType(make_sink_cache, model)

    print(
        f"[inject_qwen2] Patched model with sink_size={sink_size}, "
        f"window_size={window_size}, num_layers={num_layers}."
    )
    return model


def setup():
    _patch_attention_class()
    _register_qwen2_in_attention_sinks()