from __future__ import annotations

import argparse
import math
import os
import time
from typing import Optional, Tuple, Any, List, Dict

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark.dataset import load_pg19_text
from generation.utils import (
    append_one_to_attention_mask,
    crop_attention_mask,
    get_cache_seq_len,
    truncate_tuple_kv_cache,
)

# IMPORTANT: import your patch before model creation
from injection.inject_qwen2 import patch_qwen2_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument(
        "--mode",
        type=str,
        choices=["transformers", "windowed", "attention_sinks"],
        required=True,
    )
    parser.add_argument("--dataset_name", type=str, default="emozilla/pg19-test")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--text_column", type=str, default="text")
    parser.add_argument("--num_tokens", type=int, default=4096)
    parser.add_argument("--prefill_tokens", type=int, default=256)
    parser.add_argument("--window_size", type=int, default=1020)
    parser.add_argument("--sink_size", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device_map", type=str, default="auto")
    return parser.parse_args()


def resolve_dtype(dtype_str: str):
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[dtype_str]


def get_peak_gpu_mem_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    peak = 0
    for i in range(torch.cuda.device_count()):
        peak = max(peak, torch.cuda.max_memory_allocated(i))
    return peak / (1024 ** 2)


def reset_peak_gpu_mem():
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)


def build_model_and_tokenizer(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=resolve_dtype(args.dtype),
        device_map=args.device_map,
    )
    model.eval()

    if args.mode == "attention_sinks":
        model = patch_qwen2_model(
            model,
            sink_size=args.sink_size,
            window_size=args.window_size,
        )

    return model, tokenizer


def move_inputs_to_model(input_ids: torch.Tensor, attention_mask: torch.Tensor, model):
    """
    device_map='auto' models can accept input on the first device of embeddings.
    """
    if hasattr(model, "device"):
        device = model.device
    else:
        # fallback for sharded models
        device = next(model.parameters()).device

    return input_ids.to(device), attention_mask.to(device)


@torch.no_grad()
def prefill_model(model, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
    )
    return outputs


@torch.no_grad()
def next_token_step(
    model,
    next_input_id: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Any,
    mode: str,
    window_size: int,
):
    """
    Run one decoding step and return outputs + possibly trimmed cache.
    """
    if mode == "windowed" and past_key_values is not None:
        past_key_values = truncate_tuple_kv_cache(past_key_values, window_size=window_size)
        attention_mask = crop_attention_mask(attention_mask, window_size)

    outputs = model(
        input_ids=next_input_id,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=True,
    )

    return outputs


def token_nll_from_logits(logits: torch.Tensor, target_token: torch.Tensor) -> float:
    """
    logits: [1, 1, vocab]
    target_token: [1]
    """
    log_probs = torch.nn.functional.log_softmax(logits[:, -1, :], dim=-1)
    nll = -log_probs.gather(dim=-1, index=target_token.view(1, 1)).squeeze().item()
    return nll


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    text = load_pg19_text(
        dataset_name=args.dataset_name,
        split=args.split,
        text_column=args.text_column,
    )

    model, tokenizer = build_model_and_tokenizer(args)

    encoded = tokenizer(text, return_tensors="pt")
    full_ids = encoded["input_ids"][0]

    if full_ids.numel() < args.prefill_tokens + 2:
        raise RuntimeError("Text sample is too short after tokenization.")

    total_tokens = min(args.num_tokens, full_ids.numel() - 1)
    eval_ids = full_ids[: total_tokens + 1]  # need next-token targets

    prefill_len = min(args.prefill_tokens, total_tokens)
    prefill_ids = eval_ids[:prefill_len].unsqueeze(0)
    prefill_attn = torch.ones_like(prefill_ids)

    prefill_ids, prefill_attn = move_inputs_to_model(prefill_ids, prefill_attn, model)

    reset_peak_gpu_mem()
    t0 = time.perf_counter()
    outputs = prefill_model(model, prefill_ids, prefill_attn)
    prefill_time = time.perf_counter() - t0

    past_key_values = outputs.past_key_values
    attention_mask = prefill_attn

    records: List[Dict] = []
    total_nll = 0.0
    total_eval_steps = 0

    for step_idx in range(prefill_len, total_tokens):
        current_token = eval_ids[step_idx].view(1, 1)
        target_token = eval_ids[step_idx + 1].view(1)

        if hasattr(model, "device"):
            device = model.device
        else:
            device = next(model.parameters()).device

        current_token = current_token.to(device)
        target_token = target_token.to(device)

        attention_mask = append_one_to_attention_mask(attention_mask)

        if args.mode == "windowed":
            attention_mask = crop_attention_mask(attention_mask, args.window_size)

        t1 = time.perf_counter()
        outputs = next_token_step(
            model=model,
            next_input_id=current_token,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            mode=args.mode,
            window_size=args.window_size,
        )
        latency = time.perf_counter() - t1

        nll = token_nll_from_logits(outputs.logits, target_token)
        total_nll += nll
        total_eval_steps += 1

        past_key_values = outputs.past_key_values
        cache_len = get_cache_seq_len(past_key_values)

        ppl = math.exp(total_nll / total_eval_steps)
        peak_mem_mb = get_peak_gpu_mem_mb()

        records.append(
            {
                "step": step_idx,
                "mode": args.mode,
                "model": args.model,
                "nll": nll,
                "running_perplexity": ppl,
                "latency_sec": latency,
                "cache_len": cache_len,
                "peak_gpu_mem_mb": peak_mem_mb,
            }
        )

        if step_idx % 100 == 0:
            print(
                f"[{args.mode}] step={step_idx}/{total_tokens} "
                f"ppl={ppl:.4f} cache_len={cache_len} "
                f"latency={latency:.4f}s peak_mem={peak_mem_mb:.1f}MB"
            )

    df = pd.DataFrame(records)
    out_name = f"{args.model.replace('/', '_')}__{args.mode}.csv"
    out_path = os.path.join(args.output_dir, out_name)
    df.to_csv(out_path, index=False)

    final_ppl = math.exp(total_nll / max(total_eval_steps, 1))
    print("\nDone.")
    print(f"Model: {args.model}")
    print(f"Mode: {args.mode}")
    print(f"Prefill time: {prefill_time:.4f}s")
    print(f"Final perplexity: {final_ppl:.6f}")
    print(f"Saved CSV: {out_path}")


if __name__ == "__main__":
    main()