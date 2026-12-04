"""Zero-shot screen of candidate base models on dev73 charts through OpenAI-compatible APIs, scored with reward v6.

Each model answers the k = 0 prompt (build_dataset.messages: the single-chart prompt, which never names sepsis) for
the same seeded sample of charts. The sample keeps matched case/control pairs together, so it stays 50% septic.
Every call is logged with its tokens, latency and cost; the run stops when --max-cost is reached.

  python competition/sepsis/screen.py --models all --n 5 --keys-dir L:/Projects/white-circle/assets/keys
  python competition/sepsis/screen.py --models gpt-oss-20b,qwen3-14b --n 100
  VLLM_SERVER_URL=http://host:8000/v1 python competition/sepsis/screen.py --models vllm:<served model name>

Keys come from OPENROUTER_API_KEY / NEBIUS_API_KEY / BASETEN_API_KEY, or from the files named in PROVIDERS under
--keys-dir. They are never printed or written. Output: <out>/calls.jsonl (one line per call) and <out>/summary.json.
Only open data (PhysioNet 2019, CC BY 4.0) goes to the APIs: never point --data at MIMIC-derived charts.
"""

import argparse
import concurrent.futures as cf
import json
import os
import random
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_dataset import messages  # noqa: E402
from reward import PARSE_FAIL, balanced_score, parse, utility  # noqa: E402

try:  # the OS certificate store can be stale (seen on Windows); certifi's is current
    import certifi

    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = ssl.create_default_context()

PROVIDERS = {  # name -> (base URL, key env var, key file under --keys-dir)
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openrouter_groupchat_key_1.txt"),
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY", "nebius_key_1.txt"),
    "baseten": ("https://inference.baseten.co/v1", "BASETEN_API_KEY", "baseten_apikey_1.txt"),
}
# name -> (provider, model id, USD per 1M input tokens, USD per 1M output tokens, extra request fields). Prices as
# listed on Dec 4, 2026; OpenRouter reports the billed cost itself, the listed price is used only where it does not.
# Thinking is off wherever the model can turn it off, as in the planned GRPO run: Nemotron on Nebius otherwise writes
# its reasoning into the answer and runs past 4,096 tokens before the JSON. gpt-oss cannot turn reasoning off.
NO_THINK_TEMPLATE = {"chat_template_kwargs": {"enable_thinking": False}}
NO_THINK_OPENROUTER = {"reasoning": {"enabled": False}}
MODELS = {
    "gpt-oss-20b": ("openrouter", "openai/gpt-oss-20b", 0.17, 0.36, {}),
    "nemotron-3.5-lightning": ("nebius", "nvidia/Nemotron-3_5-Lightning", 0.06, 0.24, NO_THINK_TEMPLATE),
    "gemma-4-26b-a4b": ("openrouter", "google/gemma-4-26b-a4b-it", 0.09, 0.30, {}),  # smallest Gemma 4 served
    "ministral-3-8b": ("openrouter", "mistralai/ministral-8b-2512", 0.15, 0.15, {}),
    "qwen3-14b": ("openrouter", "qwen/qwen3-14b", 0.12, 0.24, NO_THINK_OPENROUTER),  # no host serves Qwen3-8B
    "qwen3.6-35b-a3b": ("openrouter", "qwen/qwen3.6-35b-a3b", 0.12, 0.90, NO_THINK_OPENROUTER),  # planned main model
}
DEFAULT_MODELS = ["gpt-oss-20b", "nemotron-3.5-lightning", "gemma-4-26b-a4b", "ministral-3-8b", "qwen3-14b"]


def api_key(provider, keys_dir):
    _, env, filename = PROVIDERS[provider]
    if os.environ.get(env):
        return os.environ[env]
    if keys_dir and (Path(keys_dir) / filename).exists():
        return (Path(keys_dir) / filename).read_text(encoding="utf-8").strip()
    raise SystemExit(f"no key for {provider}: set {env} or pass --keys-dir holding {filename}")


def resolve(name, keys_dir):
    """-> (base_url, key or None, model id, price_in, price_out, extra request fields)."""
    if name.startswith("vllm:"):
        base = os.environ.get("VLLM_SERVER_URL") or sys.exit("vllm:<model> needs VLLM_SERVER_URL")
        return base.rstrip("/"), None, name[5:], 0.0, 0.0, NO_THINK_TEMPLATE
    provider, model, p_in, p_out, extra = MODELS[name]
    return PROVIDERS[provider][0], api_key(provider, keys_dir), model, p_in, p_out, extra


def sample(rows, n, seed):
    """n charts, matched pairs kept together (each unit is one case and its control at the same stage)."""
    units = defaultdict(list)
    for row in rows:
        units[(row["pair"], row["case_id"].split("@")[1])].append(row)
    keys = sorted(units)
    random.Random(seed).shuffle(keys)
    picked = [row for key in keys for row in sorted(units[key], key=lambda r: -r["label"])]
    return picked[:n]


def chat(base, key, model, msgs, args, extra=None):
    body = {"model": model, "messages": msgs, "temperature": 0, "seed": args.seed, "max_tokens": args.max_tokens}
    body.update(extra or {})
    if "openrouter.ai" in base:
        body["usage"] = {"include": True}
    headers = {"Content-Type": "application/json", "User-Agent": "halo-sepsis-screen/1.0"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(f"{base}/chat/completions", json.dumps(body).encode(), headers)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=args.timeout, context=SSL_CTX) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == 3:
                raise RuntimeError(str(e)) from e
        time.sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def summarize(name, calls):
    done = [c for c in calls if not c["error"]]
    septic = [c for c in done if c["label"]]
    controls = [c for c in done if not c["label"]]
    return {
        "model": name,
        "calls": len(calls),
        "errors": len(calls) - len(done),
        "parse_rate": sum(c["ok"] for c in done) / len(done) if done else None,
        "score_v6": balanced_score([(c["label"], c["hbo"]) for c in done], [c["utility"] for c in done])
        if done
        else None,
        "sensitivity": sum(c["alarm"] for c in septic) / len(septic) if septic else None,
        "false_alarm_rate": sum(c["alarm"] for c in controls) / len(controls) if controls else None,
        "auc_p_inf": auc([c["p_inf"] for c in done], [c["label"] for c in done]),
        "cost_usd": sum(c["cost_usd"] for c in calls),
        "mean_latency_s": sum(c["latency_s"] for c in done) / len(done) if done else None,
        "mean_completion_tokens": sum(c["completion_tokens"] for c in done) / len(done) if done else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="all", help=f"comma list or 'all' ({', '.join(DEFAULT_MODELS)})")
    ap.add_argument("--data", default="competition/sepsis/data/dev73.jsonl")
    ap.add_argument("--n", type=int, default=100, help="charts per model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cost", type=float, default=5.0, help="stop when the run's total cost reaches this (USD)")
    ap.add_argument("--keys-dir", help="folder holding the key files named in PROVIDERS")
    ap.add_argument("--out", default="data/screen")
    args = ap.parse_args()

    names = DEFAULT_MODELS if args.models == "all" else args.models.split(",")
    unknown = [m for m in names if m not in MODELS and not m.startswith("vllm:")]
    if unknown:
        ap.error(f"unknown model(s) {unknown}; known: {', '.join(MODELS)}")
    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    cases = sample(rows, args.n, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lock, spent, summaries = threading.Lock(), [0.0], []

    with open(out / "calls.jsonl", "a", encoding="utf-8") as log:
        for name in names:
            base, key, model, p_in, p_out, extra = resolve(name, args.keys_dir)

            def run(case, base=base, key=key, model=model, p_in=p_in, p_out=p_out, extra=extra, name=name):
                with lock:
                    if spent[0] >= args.max_cost:
                        return None
                record = {"model": name, "model_id": model, "case_id": case["case_id"], "label": case["label"],
                          "hbo": case["hbo"], "seed": args.seed, "error": None, "latency_s": 0.0, "cost_usd": 0.0,
                          "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "ok": False,
                          "alarm": False, "action": "", "p_inf": 0.0, "utility": PARSE_FAIL, "text": ""}  # fmt: skip
                start = time.time()
                try:
                    reply = chat(base, key, model, messages(case["chart"]), args, extra)
                except RuntimeError as e:
                    record["error"] = str(e)
                else:
                    usage = reply.get("usage") or {}
                    text = (reply["choices"][0]["message"].get("content") or "") if reply.get("choices") else ""
                    ok, alarm, p_inf, action = parse(text)
                    record.update(
                        latency_s=round(time.time() - start, 2),
                        prompt_tokens=usage.get("prompt_tokens", 0),
                        completion_tokens=usage.get("completion_tokens", 0),
                        reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                        cost_usd=usage.get("cost")
                        if usage.get("cost") is not None
                        else (usage.get("prompt_tokens", 0) * p_in + usage.get("completion_tokens", 0) * p_out) / 1e6,
                        upstream=reply.get("provider"),
                        finish_reason=reply["choices"][0].get("finish_reason") if reply.get("choices") else None,
                        ok=ok,
                        alarm=alarm,
                        action=action,
                        p_inf=p_inf,
                        utility=utility(case["label"], case["hbo"], alarm) if ok else PARSE_FAIL,
                        text=text,
                    )
                with lock:
                    spent[0] += record["cost_usd"]
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                return record

            with cf.ThreadPoolExecutor(args.workers) as pool:
                calls = [c for c in pool.map(run, cases) if c is not None]
            summary = summarize(name, calls)
            summaries.append(summary)
            print(json.dumps(summary), flush=True)

    (out / "summary.json").write_text(
        json.dumps({"n": args.n, "seed": args.seed, "total_cost_usd": spent[0], "models": summaries}, indent=2),
        encoding="utf-8",
    )
    print(f"total cost ${spent[0]:.4f} -> {out}")


if __name__ == "__main__":
    main()
