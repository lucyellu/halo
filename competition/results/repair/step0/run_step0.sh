#!/usr/bin/env bash
# Repair step 0: general_check on the shipped veto (as-is and Reasoning: high) and on the base model,
# served exactly as the Modal Task 6 runs were (halo:vllm-0.32.0-1.3.0, multiturn template, max-model-len 8192).
set -uo pipefail
export HF_HOME=/tmp/hf
CODE=/outputs/repair-step0/code
OUT=/outputs/repair-step0
SHIPPED=lucy143/gpt-oss-20b-sepsis-veto
BASE=unsloth/gpt-oss-20b-BF16
mkdir -p "$OUT"
python3 -m pip install -q pandas pyarrow 2>&1 | tail -2
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$OUT/gpu.txt"

serve() {  # $1 model, $2 served name, rest: extra vllm args (default: the shipped multiturn template)
  local model=$1 name=$2; shift 2
  local extra=("$@")
  [ ${#extra[@]} -eq 0 ] && extra=(--chat-template "$CODE/gpt-oss-multiturn.jinja")
  vllm serve "$model" --served-model-name "$name" --port 8000 --max-model-len 8192 \
    --gpu-memory-utilization 0.9 "${extra[@]}" > "$OUT/vllm-$name.log" 2>&1 &
  SERVER=$!
  for i in $(seq 1 180); do
    python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=5)" 2>/dev/null \
      && { echo "server $name up after $((i*5))s"; return 0; }
    kill -0 $SERVER 2>/dev/null || break
    sleep 5
  done
  echo "server $name failed"; tail -60 "$OUT/vllm-$name.log"; return 1
}

stop() { kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null; sleep 5; }

check() {  # $1 served name, $2 out tag, rest: extra general_check args
  local name=$1 tag=$2; shift 2
  python3 "$CODE/general_check.py" --model "$name" --base-url http://127.0.0.1:8000/v1 --seed 0 \
    --out "$OUT/$tag" "$@" 2>&1 | tail -40
}

if serve "$SHIPPED" shipped; then
  python3 "$CODE/probe.py" shipped "$OUT/probe-shipped.json"
  check shipped shipped
  stop
fi
# Reasoning: high needs the Harmony template (system message "Reasoning: high", free analysis channel) and the
# toolkit's reasoning parser, which moves the analysis channel out of `content`.
if serve "$SHIPPED" shipped-high --chat-template "$CODE/gpt-oss-harmony.jinja" \
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss; then
  python3 "$CODE/probe.py" shipped-high "$OUT/probe-shipped-high.json" high
  check shipped-high shipped-reasoning-high --extra-body '{"chat_template_kwargs":{"reasoning_effort":"high"}}' --max-tokens 4096
  stop
fi
if serve "$BASE" base; then
  python3 "$CODE/probe.py" base "$OUT/probe-base.json"
  check base base
  stop
fi
echo DONE
