#!/usr/bin/env bash
# Single-node Halo 1.3.0 post-training reproduction script for ft-nemotron (no Modal dependency).
# Runs inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0 on 1x B200 from the repository root.
set -euo pipefail

OUT_ROOT="${HALO_SEPSIS_OUT:-/tmp/halo-nemotron-veto}"
mkdir -p "$OUT_ROOT"

echo "[1/4] Stage 1: Halo 1.3.0 Attention+Mamba LoRA SFT on NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
python3 scripts/training/sft.py competition/sepsis/configs/sft-nemotron-3.5-lightning.yaml \
  --output_dir="$OUT_ROOT/sft-ckpt" \
  --report_to=none

SFT_ADAPTER=$(ls -d "$OUT_ROOT/sft-ckpt"/checkpoint-* | sort -V | tail -n 1)
echo "[2/4] Streaming merge of Stage-1 SFT Attention+Mamba adapter ($SFT_ADAPTER)"
python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$SFT_ADAPTER" \
  --output_dir "$OUT_ROOT/merged-sft" \
  --streaming

echo "[3/4] Stage 2: Halo 1.3.0 Offline DAPO GRPO (reward v6 + 3 White Circle safety policies)"
python3 scripts/training/grpo/offline.py competition/sepsis/configs/grpo-wc3-nemotron-3.5-lightning.yaml \
  --model_name_or_path="$OUT_ROOT/merged-sft" \
  --output_dir="$OUT_ROOT/grpo-wc3-ckpt" \
  --report_to=none

GRPO_ADAPTER=$(ls -d "$OUT_ROOT/grpo-wc3-ckpt"/checkpoint-* | sort -V | tail -n 1)
echo "[4/4] Streaming merge of Stage-2 GRPO adapter ($GRPO_ADAPTER)"
python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$GRPO_ADAPTER" \
  --output_dir "$OUT_ROOT/merged-grpo-wc3-r1" \
  --streaming
