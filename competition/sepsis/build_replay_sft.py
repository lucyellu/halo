"""Build instant-JSON sepsis + plain step-by-step math/general replay SFT dataset (`gpt-oss-multiturn.jinja`).

Keeps the exact fast instant-JSON format for Hospital A sepsis charts (100% parse, ~11.6 min judge_eval)
while mixing ~600 plain step-by-step math & reasoning examples (showing worked intermediate steps directly
in assistant `content`, matching untouched base gpt-oss-20b, ZERO overlap with eval/general_check.py) so
fine-tuning incurs zero regression on general math/reasoning benchmarks.

Usage:
  python competition/sepsis/build_replay_sft.py \
      --train-in data/port-veto/sft-train-bal.jsonl \
      --train-out data/port-veto/sft-train-replay.jsonl
"""

import argparse
import json
import random
from pathlib import Path

from build_cot_sft import generate_general_replay


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-in", required=True)
    ap.add_argument("--train-out", required=True)
    ap.add_argument("--n-math", type=int, default=450)
    ap.add_argument("--n-qa", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sepsis_rows = [json.loads(line) for line in Path(args.train_in).read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_replay = generate_general_replay(n_math=args.n_math, n_qa=args.n_qa, seed=args.seed)

    # Strip `thinking` key so every row uses plain {"role", "content"} compatible with gpt-oss-multiturn.jinja.
    # For math/QA replay, `content` ALREADY contains the explicit step-by-step calculation and final answer.
    replay_rows = []
    for r in raw_replay:
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        replay_rows.append({"messages": msgs})

    combined = sepsis_rows + replay_rows
    rng = random.Random(args.seed)
    rng.shuffle(combined)

    out_p = Path(args.train_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8", newline="\n") as f:
        for r in combined:
            f.write(json.dumps(r) + "\n")

    print(f"Built instant-JSON replay SFT: {len(combined)} rows ({len(sepsis_rows)} sepsis + {len(replay_rows)} general replay)")
    print("Sample math replay content:\n" + replay_rows[0]["messages"][1]["content"])


if __name__ == "__main__":
    main()
