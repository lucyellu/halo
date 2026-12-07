#!/usr/bin/env bash
# Single-node Halo 1.3.0 post-training reproduction script (no Modal dependency required).
# Runs inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0 on 1x B200 from the repository root.
set -euo pipefail

OUT_ROOT="${HALO_SEPSIS_OUT:-/tmp/halo-sepsis-veto}"
mkdir -p "$OUT_ROOT"

echo "[1/4] Stage 1: Halo 1.3.0 Live-Sinks LoRA SFT (reset_sinks=false, flash_attention_4)"
python3 scripts/training/sft.py competition/sepsis/configs/sft-live-gpt-oss-20b.yaml \
  --output_dir="$OUT_ROOT/sft-live-ckpt" \
  --report_to=none

SFT_ADAPTER=$(ls -d "$OUT_ROOT/sft-live-ckpt"/checkpoint-* | sort -V | tail -n 1)
echo "[2/4] Streaming merge of Stage-1 SFT adapter ($SFT_ADAPTER)"
python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$SFT_ADAPTER" \
  --output_dir "$OUT_ROOT/merged-sft-live" \
  --streaming

echo "[3/4] Stage 2: Halo 1.3.0 Live-Sinks Offline DAPO GRPO"
python3 scripts/training/grpo/offline.py competition/sepsis/configs/grpo-wc-live-gpt-oss-20b.yaml \
  --model_name_or_path="$OUT_ROOT/merged-sft-live" \
  --output_dir="$OUT_ROOT/grpo-wc-live-ckpt" \
  --report_to=none

GRPO_ADAPTER=$(ls -d "$OUT_ROOT/grpo-wc-live-ckpt"/checkpoint-* | sort -V | tail -n 1)
echo "[4/4] Streaming merge of Stage-2 GRPO adapter ($GRPO_ADAPTER)"
python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$GRPO_ADAPTER" \
  --output_dir "$OUT_ROOT/merged-grpo-wc-live-r1" \
  --streaming
