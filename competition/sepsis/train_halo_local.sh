#!/usr/bin/env bash
# Replay three-policy GRPO from the exact Stage-1 SFT adapter and scored groups.
# Runs inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0 on 1x B200 from the repository root.
set -euo pipefail

OUT_ROOT="${HALO_SEPSIS_OUT:-/tmp/halo-sepsis-veto}"
mkdir -p "$OUT_ROOT"
OUT_ROOT=$(mktemp -d "$OUT_ROOT/run.XXXXXX")

echo "[1/4] Download the SFT adapter and scored GRPO groups"
python3 - "$OUT_ROOT" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

out = Path(sys.argv[1]).resolve()
data = out / "inputs"
pins = json.loads(Path("competition/reproduction/inputs.json").read_text(encoding="utf-8"))
training = pins["training"]
snapshot_download(
    training["repo_id"],
    revision=training["revision"],
    repo_type="dataset",
    local_dir=data,
    allow_patterns=["sft-adapter/*", "wc3-scored-groups.jsonl"],
    token=False,
)
for filename, expected in training["sha256"].items():
    with (data / filename).open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{filename}: expected SHA-256 {expected}, got {actual}")
recipe = Path("competition/sepsis/configs/grpo-wc-live-gpt-oss-20b.yaml")
config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
config.update(
    model_name_or_path=str(out / "merged-sft-live"),
    dataset=[str(data / "wc3-scored-groups.jsonl")],
    output_dir=str(out / "grpo-ckpt"),
)
(out / "grpo.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
(out / "base-revision.txt").write_text(pins["models"]["base"]["revision"] + "\n", encoding="utf-8")
PY

echo "[2/4] Streaming merge of Stage-1 SFT adapter"
python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$OUT_ROOT/inputs/sft-adapter" \
  --base_revision "$(cat "$OUT_ROOT/base-revision.txt")" \
  --output_dir "$OUT_ROOT/merged-sft-live" \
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
  --output_dir "$OUT_ROOT/merged-grpo-wc3-live-r1" \
  --streaming
