"""Score one model (base or merged) on the stage_2019.py eval sets with vLLM, greedy, reward v6.

  python eval_vllm.py --model <hub id or dir> --data eval-A.jsonl eval-B.jsonl --out <dir> \
      [--chat-template file.jinja] [--trust-remote-code] [--mamba-fp32] [--max-tokens 512]

Writes <out>/out.jsonl (one line per chart) and <out>/metrics.json ({"A-test/natural": {...}, ...}).
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from board import by_set_and_mix  # noqa: E402
from reward import parse  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

FINAL = re.compile(r".*(?:<\|channel\|>final<\|message\|>|</think>)", re.S)
SPECIAL = re.compile(r"<\|[a-z_]+\|>")


def final_answer(text):
    """The answer after any reasoning: past the last harmony final-channel marker or </think>, special tokens dropped."""
    return SPECIAL.sub("", FINAL.sub("", text, count=1)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chat-template")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--mamba-fp32", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=8192)
    args = ap.parse_args()
    rows = [json.loads(line) for f in args.data for line in Path(f).read_text(encoding="utf-8").splitlines() if line]
    extra = {"mamba_ssm_cache_dtype": "float32"} if args.mamba_fp32 else {}
    t0 = time.time()
    llm = LLM(args.model, max_model_len=args.max_model_len, gpu_memory_utilization=0.9, seed=0, max_num_seqs=256,
              trust_remote_code=args.trust_remote_code, **extra)  # fmt: skip
    tok = llm.get_tokenizer()
    template = Path(args.chat_template).read_text(encoding="utf-8") if args.chat_template else None
    prompts = [
        tok.apply_chat_template(
            r["prompt"], tokenize=False, add_generation_prompt=True, chat_template=template, enable_thinking=False
        )  # fmt: skip
        for r in rows
    ]
    t1 = time.time()
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, skip_special_tokens=False)
    outputs = llm.generate(prompts, params)
    t2 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with open(out / "out.jsonl", "w", encoding="utf-8") as f:
        for r, o in zip(rows, outputs, strict=True):
            text = o.outputs[0].text
            ok, alarm, _, _ = parse(final_answer(text))
            rec = {"case_id": r["case_id"], "set": r["set"], "mix": r["mix"], "label": r["label"], "hbo": r["hbo"],
                   "ok": ok, "alarm": alarm, "tokens": len(o.outputs[0].token_ids), "reply": text}  # fmt: skip
            rec |= {k: r[k] for k in ("xgb", "xgb_alarm") if k in r}  # task F: the risk score shown in the prompt
            records.append(rec)
            f.write(json.dumps(rec) + "\n")
    metrics = by_set_and_mix(records)
    metrics["_timing_s"] = {"load": round(t1 - t0, 1), "generate": round(t2 - t1, 1), "charts": len(rows)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
