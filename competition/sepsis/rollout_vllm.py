"""Task G: sample a group of answers per A-train chart from the current policy and score each with reward v6.

  python rollout_vllm.py --model <dir> --prompts grpo-prompts.jsonl --out groups.jsonl [--n 8] [--temperature 1.0]
      [--max-groups 800] [--keep-non-septic 1.0] [--chat-template file.jinja]

Writes Halo's offline-GRPO rows ({prompt, completions, rewards}, one row per chart) for the groups whose rewards
differ (a tied group has zero advantage), at most --max-groups of them, and <out>.stats.json. Halo normalizes
advantages per group, so every group weighs about the same whatever its reward scale; --keep-non-septic samples that
share of the non-septic charts to give the two classes the weights the class-balanced v6 gives them.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_vllm import final_answer  # noqa: E402
from reward import PARSE_FAIL, is_septic, parse, utility  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-groups", type=int, default=800)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--chat-template")
    ap.add_argument("--keep-non-septic", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rows = [json.loads(line) for line in Path(args.prompts).read_text(encoding="utf-8").splitlines() if line]
    pick = random.Random(args.seed + 1)
    rows = [r for r in rows if is_septic(r["label"], r["hbo"]) or pick.random() < args.keep_non_septic]
    t0 = time.time()
    llm = LLM(args.model, max_model_len=8192, gpu_memory_utilization=0.9, seed=args.seed, max_num_seqs=256)
    tok = llm.get_tokenizer()
    template = Path(args.chat_template).read_text(encoding="utf-8") if args.chat_template else None
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, chat_template=template)
               for r in rows]  # fmt: skip
    params = SamplingParams(n=args.n, temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens,
                            skip_special_tokens=False, seed=args.seed)  # fmt: skip
    outputs = llm.generate(prompts, params)
    gen_s = time.time() - t0
    groups, alarms, parsed, rewards_all = [], 0, 0, []
    for r, o in zip(rows, outputs, strict=True):
        answers, rewards = [], []
        for c in o.outputs:
            text = final_answer(c.text)
            ok, alarm, _, _ = parse(text)
            rewards.append(utility(r["label"], r["hbo"], alarm) if ok else PARSE_FAIL)
            answers.append([{"role": "assistant", "content": text}])
            alarms += ok and alarm
            parsed += ok
        rewards_all += rewards
        if len(set(rewards)) > 1:
            groups.append({"prompt": r["prompt"], "completions": answers, "rewards": rewards,
                           "case_id": r["case_id"], "septic": is_septic(r["label"], r["hbo"])})  # fmt: skip
    random.Random(args.seed).shuffle(groups)
    kept = groups[: args.max_groups]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps({k: g[k] for k in ("prompt", "completions", "rewards")}) + "\n" for g in kept)
    n = len(rows) * args.n
    stats = {"charts": len(rows), "septic_charts": sum(is_septic(r["label"], r["hbo"]) for r in rows), "samples": n,
             "parse_rate": parsed / n, "alarm_rate": alarms / n,
             "mean_reward": sum(rewards_all) / n, "mixed_groups": len(groups), "kept_groups": len(kept),
             "kept_septic": sum(g["septic"] for g in kept), "seconds": round(gen_s, 1)}  # fmt: skip
    Path(f"{out}.stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
