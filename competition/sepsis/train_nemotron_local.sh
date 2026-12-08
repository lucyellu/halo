#!/usr/bin/env bash
# Replay three-policy GRPO from the exact Stage-1 SFT adapter and scored groups.
# Runs inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0 on 1x B200 from the repository root.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: bash $0 SFT_ADAPTER_DIR SCORED_GROUPS_JSONL" >&2
  exit 2
fi
SFT_ADAPTER=$1
SCORED_GROUPS=$2
for input in "$SFT_ADAPTER/adapter_config.json" "$SFT_ADAPTER/adapter_model.safetensors" "$SCORED_GROUPS"; do
  if [[ ! -s "$input" ]]; then
    echo "Missing replay input: $input" >&2
    exit 1
  fi
done

OUT_ROOT="${HALO_SEPSIS_OUT:-/tmp/halo-nemotron-veto}"
mkdir -p "$OUT_ROOT"
OUT_ROOT=$(mktemp -d "$OUT_ROOT/run.XXXXXX")

echo "[1/4] Configure the run with the selected Nemotron rollout groups"
python3 - "$OUT_ROOT" "$SCORED_GROUPS" <<'PY'
import sys
from pathlib import Path

import yaml

out = Path(sys.argv[1]).resolve()
groups = Path(sys.argv[2]).resolve()
recipe = Path("competition/sepsis/configs/grpo-wc3-nemotron-3.5-lightning.yaml")
config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
config.update(
    model_name_or_path=str(out / "merged-sft"),
    dataset=[str(groups)],
    output_dir=str(out / "grpo-ckpt"),
)
(out / "grpo.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
PY

echo "[2/4] Streaming merge of Stage-1 SFT adapter"
python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$SFT_ADAPTER" \
  --output_dir "$OUT_ROOT/merged-sft" \
  --streaming

echo "[3/4] Run three-policy offline DAPO GRPO"
python3 scripts/training/grpo/offline.py "$OUT_ROOT/grpo.yaml"

GRPO_ADAPTER="$OUT_ROOT/grpo-ckpt"
if [[ ! -f "$GRPO_ADAPTER/adapter_model.safetensors" ]]; then
  GRPO_ADAPTER=$(find "$GRPO_ADAPTER" -name adapter_model.safetensors -print | sort -V | tail -n 1)
  GRPO_ADAPTER=$(dirname "${GRPO_ADAPTER:?No GRPO adapter was saved}")
fi
echo "[4/4] Streaming merge of Stage-2 GRPO adapter ($GRPO_ADAPTER)"
python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$GRPO_ADAPTER" \
  --output_dir "$OUT_ROOT/merged-grpo-wc3-r1" \
  --streaming
