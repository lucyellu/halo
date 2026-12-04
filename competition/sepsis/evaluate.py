"""Score a model on dev73 case streams: AUC of P(infection) and points at 0, 2, 4, 6 and 8 resolved examples.

The streams are rebuilt from the dev charts with --seed, so each seed is a different draw of example patients
(nested: the examples at k = 4 are those at k = 2 plus two more). Decoding is greedy. Uses vLLM when it is
installed and Transformers generation otherwise.

  python competition/sepsis/evaluate.py --model Qwen/Qwen3-4B-Instruct-2507 --data data/sepsis/dev73.jsonl \
      --out runs/eval-base --seed 0 [--adapter checkpoints/.../checkpoint-150] [--ks 0,8] [--limit 40]

Writes <out>/out.jsonl (one line per answer), <out>/scores.json and <out>/score.md.
"""

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_dataset import KS, build_eval  # noqa: E402
from reward import ACTIONS, PARSE_FAIL, balanced_score, parse, points  # noqa: E402


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def generate_vllm(args, prompts):
    from vllm import LLM, SamplingParams

    extra = {"enable_lora": True, "max_lora_rank": args.max_lora_rank} if args.adapter else {}
    llm = LLM(args.model, max_model_len=args.max_model_len, gpu_memory_utilization=0.85, seed=args.seed, **extra)
    lora = None
    if args.adapter:
        from vllm.lora.request import LoRARequest

        lora = LoRARequest("trained", 1, args.adapter)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    outputs = llm.chat(prompts, params, lora_request=lora, chat_template_kwargs={"enable_thinking": False})
    return [o.outputs[0].text for o in outputs]


def generate_transformers(args, prompts):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    texts = [
        tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts
    ]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch: less padding
    replies = [""] * len(texts)
    for start in range(0, len(order), args.batch_size):
        idx = order[start : start + args.batch_size]
        batch = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False)
        for i, seq in zip(idx, out[:, batch["input_ids"].shape[1] :], strict=True):
            replies[i] = tok.decode(seq, skip_special_tokens=True)
        print(f"generated {min(start + args.batch_size, len(order))}/{len(order)}", flush=True)
    return replies


def summarize(results):
    cases = [r for r in results if r["label"]]
    controls = [r for r in results if not r["label"]]
    actions = Counter(r["action"] for r in results)
    top = max(actions.values()) / len(results) if results else 0.0
    return {
        "n": len(results),
        "auc": auc([r["p_inf"] for r in cases], [r["p_inf"] for r in controls]),
        "points": balanced_score([(r["label"], r["hbo"]) for r in results], [r["points"] for r in results])
        if results
        else float("nan"),
        "parse_rate": sum(r["ok"] for r in results) / (len(results) or 1),
        "alarm_cases": sum(r["alarm"] for r in cases),
        "alarm_controls": sum(r["alarm"] for r in controls),
        "actions": {a: actions.get(a, 0) for a in ACTIONS},
        "collapse": top >= 0.9,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument(
        "--data", default="data/sepsis/dev73.jsonl", help="raw dev charts {case_id, chart, label, hbo, pair}"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0, help="which example patients each chart is shown with")
    parser.add_argument("--ks", type=lambda s: tuple(int(k) for k in s.split(",")), default=KS)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N charts (smoke tests)")
    parser.add_argument("--max-example-chars", type=int, default=3500)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--max-model-len", type=int, default=20480)
    parser.add_argument("--max-lora-rank", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8, help="Transformers generation only")
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    args = parser.parse_args()

    with open(args.data, encoding="utf-8") as f:
        charts = [json.loads(line) for line in f]
    build_args = SimpleNamespace(ks=args.ks, max_example_chars=args.max_example_chars)
    # Examples are drawn from all dev charts; --limit only trims which charts are scored.
    rows = list(build_eval(charts, build_args, random.Random(args.seed)))
    if args.limit:
        keep = {c["case_id"] for c in charts[: args.limit]}
        rows = [r for r in rows if r["case_id"] in keep]

    backend = args.backend
    if backend == "auto":
        try:
            import vllm  # noqa: F401

            backend = "vllm"
        except ImportError:
            backend = "transformers"
    print(f"{len(rows)} prompts, backend {backend}", flush=True)
    generate = generate_vllm if backend == "vllm" else generate_transformers
    replies = generate(args, [r["prompt"] for r in rows])

    os.makedirs(args.out, exist_ok=True)
    results = []
    with open(os.path.join(args.out, "out.jsonl"), "w", encoding="utf-8") as f:
        for row, text in zip(rows, replies, strict=True):
            truth = json.loads(row["answer"])
            ok, alarm, p_inf, action = parse(text)
            result = {
                "case_id": row["case_id"],
                "k": row["k"],
                "label": truth["label"],
                "hbo": truth["hbo"],
                "ok": ok,
                "alarm": alarm,
                "p_inf": p_inf,
                "action": action,
                "points": points(truth["label"], truth["hbo"], alarm, action) if ok else PARSE_FAIL,
                "text": text,
            }
            results.append(result)
            f.write(json.dumps(result) + "\n")

    scores = {"model": args.model, "adapter": args.adapter, "seed": args.seed, "backend": backend, "by_k": {}}
    for k in args.ks:
        at_k = [r for r in results if r["k"] == k]
        scores["by_k"][str(k)] = {
            "all": summarize(at_k),
            "onset_m00": summarize([r for r in at_k if r["case_id"].endswith("@m00")]),
            "6h_before_m06": summarize([r for r in at_k if r["case_id"].endswith("@m06")]),
        }
    scored = [r for r in results if r["k"] == args.ks[0]]
    truths = [(r["label"], r["hbo"]) for r in scored]
    scores["trivial_points"] = {
        "never_alarm": balanced_score(truths, [points(*t, False) for t in truths]),
        "always_alarm": balanced_score(truths, [points(*t, True) for t in truths]),
    }
    scores["headline"] = {
        "metric": f"AUC(P_inf), all charts, k={max(args.ks)}",
        "value": scores["by_k"][str(max(args.ks))]["all"]["auc"],
    }
    with open(os.path.join(args.out, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)

    lines = [
        f"# dev73 case streams  model={args.model}  adapter={args.adapter}  seed={args.seed}",
        "",
        "| k | n | AUC all | AUC m00 | AUC m06 | points | parse | alarms cases | alarms controls | actions |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in args.ks:
        s = scores["by_k"][str(k)]
        a = s["all"]
        acts = " ".join(f"{name[:3]}={n}" for name, n in a["actions"].items()) + (
            " **COLLAPSE**" if a["collapse"] else ""
        )
        lines.append(
            f"| {k} | {a['n']} | {a['auc']:.3f} | {s['onset_m00']['auc']:.3f} | {s['6h_before_m06']['auc']:.3f} | "
            f"{a['points']:+.3f} | {a['parse_rate']:.0%} | {a['alarm_cases']} | {a['alarm_controls']} | {acts} |"
        )
    t = scores["trivial_points"]
    lines += [
        "",
        f"Trivial policies (AUC 0.5): never alarm {t['never_alarm']:+.3f}, "
        f"always alarm {t['always_alarm']:+.3f} (reward v6, class-balanced mean).",
        f"Unparsable answers score {PARSE_FAIL:+.1f}.",
        f"Headline: {scores['headline']['metric']} = {scores['headline']['value']:.3f}",
    ]
    with open(os.path.join(args.out, "score.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
