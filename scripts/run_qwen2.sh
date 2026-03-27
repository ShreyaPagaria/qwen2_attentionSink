#!/usr/bin/env bash
set -e

export CUDA_VISIBLE_DEVICES=0

MODEL="${1:-Qwen/Qwen2.5-0.5B-Instruct}"
TOKENS="${2:-4096}"
OUTDIR="${3:-outputs}"

python benchmark/perplexity.py \
  --model "$MODEL" \
  --mode transformers \
  --num_tokens "$TOKENS" \
  --output_dir "$OUTDIR"

python benchmark/perplexity.py \
  --model "$MODEL" \
  --mode windowed \
  --num_tokens "$TOKENS" \
  --window_size 1024 \
  --output_dir "$OUTDIR"

python benchmark/perplexity.py \
  --model "$MODEL" \
  --mode attention_sinks \
  --num_tokens "$TOKENS" \
  --sink_size 4 \
  --window_size 1020 \
  --output_dir "$OUTDIR"