"""Task 2 (step 1 of each GRPO round): sample n completions per prompt from the current veto policy with vLLM
and score each with reward v6, writing candidate groups for White Circle scoring + Halo offline GRPO.

  python rollout_port_veto.py --model <dir> --prompts grpo-prompts.jsonl --out raw_groups.jsonl \
      --n 8 --temperature 1.0 --n-true 600 --n-false 600 --max-mixed 250 --max-unanimous 50 \
      --target-true-share 0.75 --seed 0 [--chat-template file.jinja]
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
    ap.add_argument("--n-true", type=int, default=800, help="true-alarm prompts to roll out")
    ap.add_argument("--n-false", type=int, default=800, help="false-alarm prompts to roll out")
    ap.add_argument("--max-mixed", type=int, default=300, help="max mixed-v6 groups to keep for WC+GRPO")
    ap.add_argument("--max-unanimous", type=int, default=50, help="extra unanimous groups for WC reason signal")
    ap.add_argument("--target-true-share", type=float, default=0.75, help="share of true-alarm groups among mixed")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--chat-template")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--mamba-fp32", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    all_rows = [json.loads(line) for line in Path(args.prompts).read_text(encoding="utf-8").splitlines() if line]
    rng = random.Random(args.seed)
    true_rows = [r for r in all_rows if r.get("true_alarm") or is_septic(r["label"], r["hbo"])]
    false_rows = [r for r in all_rows if not (r.get("true_alarm") or is_septic(r["label"], r["hbo"]))]
    rng.shuffle(true_rows)
    rng.shuffle(false_rows)
    rows = true_rows[: args.n_true] + false_rows[: args.n_false]
    rng.shuffle(rows)

    t0 = time.time()
    cfg_p = Path(args.model) / "config.json"
    cfg_type = json.loads(cfg_p.read_text(encoding="utf-8")).get("model_type", "") if cfg_p.exists() else ""
    is_nemotron = "nemotron" in args.model.lower() or cfg_type.startswith("nemotron") or args.mamba_fp32
    extra = {"mamba_ssm_cache_dtype": "float32"} if is_nemotron else {"enable_prefix_caching": True}
    llm = LLM(
        args.model,
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        seed=args.seed,
        max_num_seqs=256,
        trust_remote_code=args.trust_remote_code or is_nemotron,
        **extra,
    )
    tok = llm.get_tokenizer()
    template = Path(args.chat_template).read_text(encoding="utf-8") if (args.chat_template and not is_nemotron) else None
    prompts = []
    for r in rows:
        if is_nemotron:
            try:
                p_txt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p_txt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        else:
            p_txt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, chat_template=template)
        prompts.append(p_txt)
    params = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=1.0,
        max_tokens=args.max_tokens,
        skip_special_tokens=False,
        seed=args.seed,
    )
    outputs = llm.generate(prompts, params, use_tqdm=False)
    gen_s = time.time() - t0

    mixed_true, mixed_false, unan = [], [], []
    alarms = parsed = 0
    rewards_all = []
    for r, o in zip(rows, outputs, strict=True):
        answers, rewards = [], []
        for c in o.outputs:
            text = final_answer(c.text)
            ok, alarm, _, _ = parse(text)
            rewards.append(utility(r["label"], r["hbo"], alarm) if ok else PARSE_FAIL)
            answers.append([{"role": "assistant", "content": text}])
            alarms += int(ok and alarm)
            parsed += int(ok)
        rewards_all.extend(rewards)
        is_true = bool(r.get("true_alarm") or is_septic(r["label"], r["hbo"]))
        rec = {
            "case_id": r["case_id"],
            "label": int(r["label"]),
            "hbo": r["hbo"],
            "true_alarm": is_true,
            "mixed_v6": len(set(rewards)) > 1,
            "prompt": r["prompt"],
            "completions": answers,
            "v6_rewards": rewards,
        }
        if rec["mixed_v6"]:
            (mixed_true if is_true else mixed_false).append(rec)
        else:
            unan.append(rec)

    rng.shuffle(mixed_true)
    rng.shuffle(mixed_false)
    rng.shuffle(unan)

    want_true = round(args.max_mixed * args.target_true_share)
    want_false = args.max_mixed - want_true
    kept_true = mixed_true[:want_true]
    kept_false = mixed_false[:want_false]
    # If one class has fewer mixed groups than desired, fill remaining slots up to max_mixed without collapsing balance
    if len(kept_true) < want_true:
        kept_false = mixed_false[: min(len(mixed_false), max(want_false, len(kept_true)))]
    kept = kept_true + kept_false + unan[: args.max_unanimous]
    rng.shuffle(kept)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for g in kept:
            f.write(json.dumps(g) + "\n")

    n_total = len(rows) * args.n
    stats = {
        "prompts_rolled": len(rows),
        "true_prompts": min(len(true_rows), args.n_true),
        "false_prompts": min(len(false_rows), args.n_false),
        "samples": n_total,
        "parse_rate": round(parsed / max(1, n_total), 4),
        "keep_alarm_rate": round(alarms / max(1, n_total), 4),
        "mean_v6_reward": round(sum(rewards_all) / max(1, n_total), 4),
        "mixed_true_found": len(mixed_true),
        "mixed_false_found": len(mixed_false),
        "kept_mixed_true": len(kept_true),
        "kept_mixed_false": len(kept_false),
        "kept_unanimous": min(len(unan), args.max_unanimous),
        "kept_total_groups": len(kept),
        "seconds": round(gen_s, 1),
    }
    Path(f"{out}.stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
