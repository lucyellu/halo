#!/usr/bin/env bash
# Run the public-weight evaluation in the digest-pinned Halo image.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash competition/reproduction/run_gpu.sh /path/to/new-output-directory" >&2
  exit 2
fi

checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
destination=$(realpath -m -- "$1")
if [[ -e "$destination" ]]; then
  echo "Choose a new output directory: $destination" >&2
  exit 2
fi
image=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["images"]["evaluation"])' \
  < "$checkout/competition/reproduction/inputs.json")
case "$destination/" in
  "$checkout/"*) echo "Choose an output directory outside the checkout." >&2; exit 2 ;;
esac
mkdir -p -- "$destination"

docker run --rm --gpus all --ipc=host --workdir /workspace --entrypoint python3 \
  --env HF_HOME=/hf --env HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  --volume halo-sepsis-repro-hf:/hf --volume "$checkout:/workspace:ro" --volume "$destination:/output" \
  "$image" competition/sepsis/reproduce.py gpu --out /output/run
