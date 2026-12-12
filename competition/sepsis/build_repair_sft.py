"""Build the arithmetic-repair SFT mix: sepsis instant-JSON rows plus math/QA replay that reasons in `thinking`.

Sepsis rows are copied unchanged from the instant-JSON SFT file (no `thinking` key), so under
gpt-oss-multiturn-thinking.jinja they render byte-identical to gpt-oss-multiturn.jinja. Math rows keep the
worked steps in `thinking` (the Harmony analysis channel) and put only the final result line in `content`;
QA rows keep their `thinking` and answer. Replay comes from build_cot_sft.generate_general_replay, which
shares no item with eval/general_check.py.

Usage:
  python competition/sepsis/build_repair_sft.py \
      --sepsis-train data/port-veto/sft-train-replay.jsonl --sepsis-val data/port-veto/sft-val.jsonl \
      --train-out data/port-veto/sft-train-repair.jsonl --val-out data/port-veto/sft-val-repair.jsonl
"""

import argparse
import json
import random
from pathlib import Path

from build_cot_sft import generate_general_replay


def read_sepsis(path: str) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if any("<chart>" in m["content"] for m in r["messages"])]


def replay_rows(n_math: int, n_qa: int, seed: int) -> list[dict]:
    rows = []
    for i, r in enumerate(generate_general_replay(n_math=n_math, n_qa=n_qa, seed=seed)):
        user, asst = r["messages"]
        content = asst["content"]
        thinking = asst["thinking"]
        if i < n_math:  # worked steps go to the analysis channel; content keeps the final line only
            thinking = f"{thinking}\n{content}"
            content = content.strip().splitlines()[-1]
        rows.append({"messages": [user, {"role": "assistant", "thinking": thinking, "content": content}]})
    return rows


def write(path: str, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sepsis-train", required=True)
    ap.add_argument("--sepsis-val", required=True)
    ap.add_argument("--train-out", required=True)
    ap.add_argument("--val-out", required=True)
    ap.add_argument("--n-math", type=int, default=300)
    ap.add_argument("--n-qa", type=int, default=100)
    ap.add_argument("--n-val", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    replay = replay_rows(args.n_math, args.n_qa, args.seed)
    sepsis = rng.sample(read_sepsis(args.sepsis_train), len(replay))
    train = replay + sepsis
    rng.shuffle(train)

    val_replay = replay_rows(args.n_val * 3 // 4, args.n_val // 4, args.seed + 1)
    val = val_replay + rng.sample(read_sepsis(args.sepsis_val), len(val_replay))
    rng.shuffle(val)

    write(args.train_out, train)
    write(args.val_out, val)
    print(json.dumps({"train": len(train), "train_replay": len(replay), "train_sepsis": len(sepsis), "val": len(val)}))


if __name__ == "__main__":
    main()
