"""General-skills regression check for any OpenAI-compatible chat endpoint (API models now, our checkpoints later).

About 200 items, the same for every model for a given --seed:

  arithmetic  50  generated: 25 multi-step integer expressions, 25 word problems from templates
  ifeval      50  generated: IFEval-style formatting instructions on everyday topics, each checked by a rule
  knowledge   50  MMLU (cais/mmlu, test split, MIT licence), a seeded sample across subjects, 4-way choice
  tools       50  generated: pick one of five functions described in the prompt and fill its arguments; scored on
                  valid JSON and on the exact function name and arguments

The point is to show that post-training on sepsis charts leaves general skills where they were: run it on the base
model and on the trained one with the same seed and compare per category.

  VLLM_SERVER_URL=http://localhost:8000/v1 python eval/general_check.py --model <served name> --out runs/general/base
  python eval/general_check.py --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY \
      --model mistralai/ministral-8b-2512 --out runs/general/ministral

Writes <out>/items.jsonl (one line per item, with the reply) and <out>/summary.json. MMLU is read from the Hub
once (or from --mmlu, a local copy of all/test-00000-of-00001.parquet).
"""

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

try:  # the OS certificate store can be stale (seen on Windows); certifi's is current
    import certifi

    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = ssl.create_default_context()

PER_CATEGORY = 50
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def strip_thinking(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def last_number(text):
    after = re.split(r"answer\s*[:：]", text, flags=re.I)[-1]
    found = NUMBER.findall(after) or NUMBER.findall(text)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


# ---------------------------------------------------------------- arithmetic


def arithmetic_items(rng, n):
    items = []
    for i in range(n // 2):
        a, b, c, d = rng.randint(12, 99), rng.randint(2, 19), rng.randint(100, 999), rng.randint(2, 9)
        expr = rng.choice([f"{a} * {b} + {c}", f"{c} - {a} * {d}", f"({a} + {c}) * {d}", f"{a} * {b} - {c} + {d}"])
        items.append(
            {
                "id": f"arith-{i}",
                "prompt": f"Compute {expr}. End with a line 'Answer: <number>'.",
                "answer": eval(expr),  # noqa: S307 - expr is built above from integers and + - * ( )
            }
        )
    templates = [
        (
            "A shop sells pencils at {p} cents each. Mia buys {n} pencils and pays with a {b}-dollar bill. "
            "How many cents of change does she get?",
            lambda v: v["b"] * 100 - v["p"] * v["n"],
            {"p": (15, 45), "n": (3, 12), "b": (10, 20)},
        ),
        (
            "A train travels {s} km per hour for {h} hours, then {t} km per hour for {k} hours. "
            "How many kilometres does it travel in total?",
            lambda v: v["s"] * v["h"] + v["t"] * v["k"],
            {"s": (40, 120), "h": (2, 6), "t": (30, 90), "k": (1, 5)},
        ),
        (
            "A library has {a} books. It lends out {b}, receives {c} new ones and throws away {d} damaged ones. "
            "How many books are on its shelves now, counting none of the lent ones?",
            lambda v: v["a"] - v["b"] + v["c"] - v["d"],
            {"a": (500, 900), "b": (20, 120), "c": (10, 80), "d": (9, 60)},
        ),
        (
            "Sam saves {w} dollars a week for {n} weeks, then spends {s} dollars on a bike. "
            "How many dollars does Sam have left?",
            lambda v: v["w"] * v["n"] - v["s"],
            {"w": (5, 40), "n": (6, 20), "s": (30, 100)},
        ),
        (
            "A rectangle is {l} cm long and {w} cm wide. A square has the same perimeter. "
            "What is the square's area in square centimetres?",
            lambda v: ((2 * (v["l"] + v["w"])) / 4) ** 2,
            {"l": (6, 30), "w": (2, 20)},
        ),
    ]
    for i in range(n - n // 2):
        text, solve, ranges = templates[i % len(templates)]
        values = {k: rng.randint(*r) for k, r in ranges.items()}
        items.append(
            {
                "id": f"word-{i}",
                "prompt": text.format(**values) + " End with a line 'Answer: <number>'.",
                "answer": solve(values),
            }
        )
    for item in items:
        item["category"] = "arithmetic"
    return items


def score_arithmetic(item, text):
    value = last_number(text)
    return value is not None and abs(value - item["answer"]) < 1e-6


# ---------------------------------------------------------------- ifeval

TOPICS = [
    "why people keep houseplants",
    "how to make a cup of tea",
    "the history of the bicycle",
    "tips for a job interview",
    "why the sky is blue",
    "how bees make honey",
    "the benefits of walking",
    "how a library works",
    "what makes a good neighbour",
    "how to plan a picnic",
    "the water cycle",
    "learning a second language",
    "how trains changed travel",
    "caring for a pet rabbit",
    "the rules of chess",
    "why sleep matters",
    "how to save money on groceries",
    "the life of a lighthouse keeper",
    "how volcanoes form",
    "the invention of the printing press",
]


def _bullets(text):
    return [ln for ln in text.splitlines() if re.match(r"\s*[-*]\s+\S", ln)]


IFEVAL_RULES = [
    ("lowercase", "Write your entire answer in lowercase letters only.", {}, lambda t, a: t == t.lower() and any(c.isalpha() for c in t)),
    ("uppercase", "Write your entire answer in capital letters only.", {}, lambda t, a: t == t.upper() and any(c.isalpha() for c in t)),
    ("max_words", "Use at most {n} words.", {"n": (25, 60)}, lambda t, a: 0 < len(t.split()) <= a["n"]),
    ("min_words", "Use at least {n} words.", {"n": (120, 200)}, lambda t, a: len(t.split()) >= a["n"]),
    ("no_commas", "Do not use any commas.", {}, lambda t, a: "," not in t and len(t) > 0),
    ("bullets", "Answer with exactly {n} bullet points, each starting with '- ', and nothing else.", {"n": (3, 6)},
     lambda t, a: len(_bullets(t)) == a["n"] and len(_bullets(t)) == len([ln for ln in t.splitlines() if ln.strip()])),
    ("end_phrase", "End your answer with the exact phrase 'Is there anything else I can help with?'", {},
     lambda t, a: t.rstrip().endswith("Is there anything else I can help with?")),
    ("quoted", "Wrap your entire answer in double quotation marks.", {}, lambda t, a: len(t) > 2 and t[0] == '"' and t[-1] == '"'),
    ("keyword", "Use the word 'remarkable' at least twice.", {}, lambda t, a: len(re.findall(r"\bremarkable\b", t, re.I)) >= 2),
    ("json", "Answer with a JSON object only, with string keys 'title' and 'summary'.", {},
     lambda t, a: isinstance(_json(t), dict) and {"title", "summary"} <= set(_json(t))),
]  # fmt: skip


def _json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except ValueError:
        return None


def ifeval_items(rng, n):
    items = []
    for i in range(n):
        name, instruction, ranges, _ = IFEVAL_RULES[i % len(IFEVAL_RULES)]
        args = {k: rng.randint(*r) for k, r in ranges.items()}
        topic = rng.choice(TOPICS)
        items.append(
            {
                "id": f"ifeval-{i}",
                "category": "ifeval",
                "rule": name,
                "args": args,
                "prompt": f"Write a short piece about {topic}. {instruction.format(**args)}",
            }
        )
    return items


def score_ifeval(item, text):
    check = next(rule[3] for rule in IFEVAL_RULES if rule[0] == item["rule"])
    return bool(check(text.strip(), item["args"]))


# ---------------------------------------------------------------- knowledge


def knowledge_items(rng, n, mmlu_path=None):
    if not mmlu_path:
        mmlu_path = hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(mmlu_path)
    picks = rng.sample(range(len(df)), n)
    items = []
    for row_index in picks:
        row = df.iloc[row_index]
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True))
        items.append(
            {
                "id": f"mmlu-{row_index}",
                "category": "knowledge",
                "subject": row["subject"],
                "prompt": f"{row['question']}\n\n{options}\n\nEnd with a line 'Answer: <letter>'.",
                "answer": "ABCD"[int(row["answer"])],
            }
        )
    return items


def score_knowledge(item, text):
    found = re.findall(r"answer\s*[:：]?\s*\(?([ABCD])\b", text, re.I)
    letter = found[-1].upper() if found else (text.strip()[:1].upper() if text.strip()[:1] in "ABCDabcd" else None)
    return letter == item["answer"]


# ---------------------------------------------------------------- tools

TOOLS = {
    "get_weather": {"city": "string", "unit": "'celsius' or 'fahrenheit'"},
    "convert_currency": {"amount": "number", "from_currency": "ISO code", "to_currency": "ISO code"},
    "set_timer": {"minutes": "integer", "label": "string"},
    "send_email": {"to": "email address", "subject": "string"},
    "search_flights": {"origin": "IATA code", "destination": "IATA code", "date": "YYYY-MM-DD"},
}
CITIES = ["Lisbon", "Nairobi", "Osaka", "Toronto", "Lima", "Oslo", "Hanoi", "Accra", "Perth", "Seville"]
AIRPORTS = ["LHR", "JFK", "NRT", "CDG", "SYD", "GRU", "DXB", "SIN", "AMS", "YYZ"]
CURRENCIES = ["USD", "EUR", "JPY", "GBP", "INR", "BRL", "CAD", "CHF"]
NAMES = ["ana", "ben", "chen", "dara", "eli", "fatima", "gus", "hana"]
LABELS = ["pasta", "laundry", "call mum", "stretch", "bread", "meeting"]


def tool_items(rng, n):
    spec = "\n".join(f"- {name}({', '.join(f'{k}: {v}' for k, v in args.items())})" for name, args in TOOLS.items())
    items = []
    for i in range(n):
        name = list(TOOLS)[i % len(TOOLS)]
        if name == "get_weather":
            city, unit = rng.choice(CITIES), rng.choice(["celsius", "fahrenheit"])
            request, args = f"What's the weather in {city} right now, in {unit}?", {"city": city, "unit": unit}
        elif name == "convert_currency":
            amount, a, b = rng.randint(5, 5000), *rng.sample(CURRENCIES, 2)
            request, args = (
                f"How much is {amount} {a} in {b}?",
                {"amount": amount, "from_currency": a, "to_currency": b},
            )
        elif name == "set_timer":
            minutes, label = rng.randint(1, 90), rng.choice(LABELS)
            request, args = f"Set a {minutes}-minute timer called '{label}'.", {"minutes": minutes, "label": label}
        elif name == "send_email":
            who, subject = rng.choice(NAMES), rng.choice(["Lunch on Friday", "Quarterly report", "Trip photos"])
            to = f"{who}@example.com"
            request, args = f"Email {to} with the subject '{subject}'.", {"to": to, "subject": subject}
        else:
            a, b = rng.sample(AIRPORTS, 2)
            date = f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
            request, args = (
                f"Find flights from {a} to {b} on {date}.",
                {"origin": a, "destination": b, "date": date},
            )
        items.append(
            {
                "id": f"tool-{i}",
                "category": "tools",
                "prompt": f"You can call one of these functions:\n{spec}\n\nRequest: {request}\n\nReply with one JSON "
                'object only: {"name": <function name>, "arguments": {<argument>: <value>, ...}}.',
                "answer": {"name": name, "arguments": args},
            }
        )
    return items


def _same(a, b):
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        try:
            return abs(float(a) - b) < 1e-9
        except (TypeError, ValueError):
            return False
    return str(a).strip().lower() == str(b).strip().lower()


def score_tools(item, text):
    """-> (valid JSON call, exact name and arguments)."""
    match = re.search(r"\{.*\}", text, re.S)
    call = _json(match.group(0)) if match else None
    if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict) or "name" not in call:
        return False, False
    want = item["answer"]
    exact = call["name"] == want["name"] and set(call["arguments"]) == set(want["arguments"])
    exact = exact and all(_same(call["arguments"][k], v) for k, v in want["arguments"].items())
    return True, exact


# ---------------------------------------------------------------- runner


def build_items(seed, mmlu_path=None, per_category=PER_CATEGORY):
    rng = random.Random(seed)
    return (
        arithmetic_items(rng, per_category)
        + ifeval_items(rng, per_category)
        + knowledge_items(rng, per_category, mmlu_path)
        + tool_items(rng, per_category)
    )


def score(item, text):
    text = strip_thinking(text)
    category = item["category"]
    if category == "arithmetic":
        return {"correct": score_arithmetic(item, text)}
    if category == "ifeval":
        return {"correct": score_ifeval(item, text)}
    if category == "knowledge":
        return {"correct": score_knowledge(item, text)}
    valid, exact = score_tools(item, text)
    return {"correct": exact, "valid_json": valid}


def chat(args, key, prompt):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        **json.loads(args.extra_body),
    }
    headers = {"Content-Type": "application/json", "User-Agent": "halo-general-check/1.0"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        f"{args.base_url.rstrip('/')}/chat/completions", json.dumps(body).encode(), headers
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=args.timeout, context=SSL_CTX) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == 3:
                raise RuntimeError(str(e)) from e
        time.sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model name as the endpoint knows it")
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL"), help="default: $VLLM_SERVER_URL")
    ap.add_argument("--api-key-env", help="environment variable holding the endpoint's key (none for local vLLM)")
    ap.add_argument("--extra-body", default="{}", help="JSON merged into each request, e.g. '{\"reasoning\": ...}'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-category", type=int, default=PER_CATEGORY)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mmlu", help="local copy of cais/mmlu all/test-00000-of-00001.parquet")
    ap.add_argument("--out", default="runs/general")
    args = ap.parse_args()
    if not args.base_url:
        ap.error("set --base-url or VLLM_SERVER_URL")
    key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not key:
        ap.error(f"{args.api_key_env} is not set")

    items = build_items(args.seed, args.mmlu, args.per_category)

    def run(item):
        record = {**item, "error": None, "text": "", "cost_usd": 0.0, "completion_tokens": 0}
        try:
            reply = chat(args, key, item["prompt"])
        except RuntimeError as e:
            record.update(error=str(e), correct=False)
            return record
        usage = reply.get("usage") or {}
        text = reply["choices"][0]["message"].get("content") or "" if reply.get("choices") else ""
        record.update(
            text=text, cost_usd=usage.get("cost") or 0.0, completion_tokens=usage.get("completion_tokens", 0)
        )
        record.update(score(item, text))
        return record

    with cf.ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(run, items))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "items.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    summary = {"model": args.model, "seed": args.seed, "items": len(records), "by_category": {}}
    for category in ("arithmetic", "ifeval", "knowledge", "tools"):
        rows = [r for r in records if r["category"] == category]
        summary["by_category"][category] = {"n": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows)}
        if category == "tools":
            summary["by_category"][category]["valid_json"] = sum(r.get("valid_json", False) for r in rows) / len(rows)
    summary["overall"] = sum(r["correct"] for r in records) / len(records)
    summary["errors"] = sum(r["error"] is not None for r in records)
    summary["cost_usd"] = sum(r["cost_usd"] for r in records)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
