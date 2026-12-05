"""Tasks J and K: veto replies plus P(veto) for one model, greedy, with vLLM.

The reply is forced to open with '{"decision": "' (every veto model's replies already do), so the first generated
token picks keep or veto; P(veto) = p(hold) / (p(hold) + p(alarm)) from that token's top-20 log-probs.

  python veto_vllm.py --model <dir> --out <dir> --data a-val=sft-val.jsonl b-snap=eval-veto-B.jsonl \
      replay=replay-prompts.jsonl [--chat-template file.jinja]

Rows carry "prompt" (a chat) or "messages" (prompt + target answer, as sft-val: the target is dropped and its
decision becomes label_keep). Writes <out>/<name>.jsonl per set, in chunks, so a timeout keeps what was done.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reward import parse  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

PREFIX = '{"decision": "'
CHUNK = 4000


def p_veto(top):
    """P(hold) / (P(hold) + P(alarm)) over the first token's top log-probs; None when neither word starts there."""
    hold = alarm = 0.0
    for lp in top.values():
        word = (lp.decoded_token or "").strip()
        if word and "hold".startswith(word):
            hold += math.exp(lp.logprob)
        elif word and "alarm".startswith(word):
            alarm += math.exp(lp.logprob)
    return hold / (hold + alarm) if hold + alarm else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", nargs="+", required=True, help="name=jsonl")
    ap.add_argument("--chat-template")
    ap.add_argument("--max-tokens", type=int, default=96)
    args = ap.parse_args()
    llm = LLM(args.model, max_model_len=8192, gpu_memory_utilization=0.9, seed=0, max_num_seqs=256,
              enable_prefix_caching=True)  # fmt: skip
    tok = llm.get_tokenizer()
    template = Path(args.chat_template).read_text(encoding="utf-8") if args.chat_template else None
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=20, skip_special_tokens=False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    timing = {}
    for spec in args.data:
        name, path = spec.split("=", 1)
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
        t0 = time.time()
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for start in range(0, len(rows), CHUNK):
                chunk = rows[start : start + CHUNK]
                chats = [r.get("prompt") or r["messages"][:-1] for r in chunk]
                prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, chat_template=template)
                           + PREFIX for c in chats]  # fmt: skip
                for i, (r, o) in enumerate(zip(chunk, llm.generate(prompts, params, use_tqdm=False), strict=True)):
                    gen = o.outputs[0]
                    reply = PREFIX + gen.text
                    ok, alarm, _, _ = parse(reply.split("<|", 1)[0].strip())
                    rec = {"case_id": r.get("case_id", f"{name}-{start + i}"), "ok": ok, "alarm": alarm,
                           "p_veto": p_veto(gen.logprobs[0]), "reply": reply}  # fmt: skip
                    if "messages" in r:
                        rec["label_keep"] = json.loads(r["messages"][-1]["content"])["decision"] == "alarm"
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{name}: {start + len(chunk)}/{len(rows)} in {time.time() - t0:.0f} s", flush=True)
        timing[name] = {"rows": len(rows), "seconds": round(time.time() - t0, 1)}
    (out / "timing.json").write_text(json.dumps(timing, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
