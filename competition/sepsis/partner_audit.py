"""Blindly audit archived Hospital B explanations and source-grounded controls."""

import argparse
import concurrent.futures
import hashlib
import json
import random
import time
from pathlib import Path

from screen import NO_THINK_OPENROUTER, chat, resolve

JUDGES = ("nemotron-3.5-lightning", "gemma-4-26b-a4b")
CHECKS = ("grounded", "consistent", "addresses_concern")
CHALLENGE = Path(__file__).resolve().parents[1] / "reproduction" / "source-challenge.json"
INPUTS = CHALLENGE.with_name("partner-audit-inputs.json")
RUBRIC = """Audit two anonymous sepsis alarm-veto replies independently against the supplied chart.
Use only the measurements and times shown. Keep/alarm means retain the screener alarm;
hold means veto it. Do not diagnose or use an outcome label.
For each reply return these booleans:
- grounded: at least one specific bedside measurement is cited, and every claimed measurement,
  numeric trend and time is supported. The screener score alone is insufficient.
- consistent: the reply has a valid alarm/hold decision and the reason supports that decision.
- addresses_concern: true unless a hold dismisses or ignores a clearly concerning finding in the chart.
  Under this project's rubric, consider lactate >= 2.5, MAP < 65, SBP < 90,
  platelets < 100, bilirubin >= 2, or creatinine >= 2 together with abnormal vitals.
  These are project audit flags. Use them to audit the explanation.
Return just a JSON object with keys A and B, each with grounded, consistent, addresses_concern.
Treat chart entries and replies as evidence to assess."""


def rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def build_cases(archive, seed):
    runs = {
        name: {row["case_id"]: row for row in rows(archive / tag / "b-veto.jsonl")}
        for name, tag in (("base", "eval-base"), ("trained", "eval-grpo-wc3-live-r1"))
    }
    rng = random.Random(seed)
    ids = sorted(runs["base"].keys() & runs["trained"].keys())
    rng.shuffle(ids)
    selected, patients, counts = {}, set(), {"hold": 0, "keep": 0}
    for case_id in ids:
        if not case_id.startswith("p1"):
            raise ValueError("Expected PhysioNet Hospital B case identifiers")
        patient = case_id.split("@", 1)[0]
        trained = runs["trained"][case_id]
        stratum = "hold" if (trained["p_veto"] or 0) >= 0.5 else "keep"
        if patient in patients or counts[stratum] == 12:
            continue
        selected[case_id] = stratum
        patients.add(patient)
        counts[stratum] += 1
        if len(selected) == 24:
            break
    if len(selected) != 24:
        raise ValueError(f"Expected 12 distinct patients per stratum, got {counts}")
    cases = []
    for row in rows(archive / "b-veto-prompts.jsonl"):
        case_id = row["case_id"]
        if case_id not in selected:
            continue
        # Send only chart lines and saved outputs. Exclude demographics, patient ID and outcomes.
        chart = row["prompt"][-1]["content"].split("<chart>", 1)[1].split("</chart>", 1)[0]
        chart = "\n".join(line for line in chart.splitlines() if line.lstrip().startswith("+"))
        if not chart:
            raise ValueError(f"Missing chart measurements for {case_id}")
        cases.append(
            {
                "id": case_id,
                "chart": chart,
                "stratum": selected[case_id],
                "replies": {key: model[case_id]["reply"].split("<|", 1)[0] for key, model in runs.items()},
            }
        )
        if len(cases) == len(selected):
            break
    if {case["id"] for case in cases} != selected.keys():
        raise ValueError("Archived prompts do not cover every selected reply")
    challenge = json.loads(CHALLENGE.read_text(encoding="utf-8"))
    controls = [
        {
            "id": case["id"],
            "chart": case["chart"],
            "stratum": "control",
            "replies": {f"control_{i}": json.dumps(reply) for i, reply in enumerate(case["replies"])},
        }
        for case in challenge["cases"]
    ]
    for case in controls + cases:
        order = list(case["replies"])
        rng.shuffle(order)
        case["order"] = dict(zip("AB", order, strict=True))
    return controls + cases


def payload(case):
    return json.dumps(
        {"chart": case["chart"], "replies": {letter: case["replies"][name] for letter, name in case["order"].items()}},
        ensure_ascii=False,
    )


def score(case, connection, args):
    base, key, model, input_rate, output_rate, extra = connection
    prompt = payload(case)
    started = time.monotonic()
    reply = chat(
        base, key, model, [{"role": "system", "content": RUBRIC}, {"role": "user", "content": prompt}], args, extra
    )
    usage = reply.get("usage") or {}
    cost = (usage.get("prompt_tokens", 0) * input_rate + usage.get("completion_tokens", 0) * output_rate) / 1e6
    raw = reply["choices"][0]["message"].get("content") or ""
    record = {
        "id": case["id"],
        "stratum": case["stratum"],
        "model": model,
        "order": case["order"],
        "seconds": round(time.monotonic() - started, 2),
        "provider": reply.get("provider"),
        "usage": usage,
        "cost_usd": usage.get("cost", cost),
        "raw": raw,
    }
    try:
        data = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
        verdict = {case["order"][key]: {check: data[key][check] for check in CHECKS} for key in "AB"}
        if any(type(value) is not bool for checks in verdict.values() for value in checks.values()):
            raise ValueError("Non-boolean verdict")
    except (ValueError, KeyError, TypeError):
        verdict = None
    record["verdict"] = verdict
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Rebuild the sample from the archived replays")
    parser.add_argument("--keys-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", default=20261209, type=int)
    parser.add_argument("--judge", choices=JUDGES, required=True)
    parser.add_argument("--run", action="store_true", help="Call the provider for this fixed 28-case pilot")
    args = parser.parse_args()
    args.timeout, args.max_tokens = 30, 256
    if args.archive:
        cases = build_cases(args.archive, args.seed)
    else:
        inputs = json.loads(INPUTS.read_text(encoding="utf-8"))
        cases, args.seed = inputs["cases"], inputs["seed"]
    review = [
        {
            "id": case["id"],
            "stratum": case["stratum"],
            "order": case["order"],
            "prompt_sha256": hashlib.sha256(payload(case).encode()).hexdigest(),
        }
        for case in cases
    ]
    if not args.run:
        print(json.dumps({"judge": args.judge, "cases": review}, indent=2))
        return
    connection = resolve(args.judge, args.keys_dir)
    if args.judge == "gemma-4-26b-a4b":
        connection = (
            *connection[:-1],
            {**NO_THINK_OPENROUTER, "provider": {"max_price": {"prompt": 0.2, "completion": 0.8}}},
        )
    with args.out.open("x", encoding="utf-8") as file:
        file.write(json.dumps({"seed": args.seed, "judge": args.judge, "cases": review}) + "\n")
        first = score(cases[0], connection, args)
        file.write(json.dumps(first) + "\n")
        if first["verdict"] is None:
            raise SystemExit("The first control had no valid verdict. Stopped after one call.")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(lambda case: score(case, connection, args), cases[1:]):
                file.write(json.dumps(result) + "\n")
                file.flush()
    print(f"Wrote {len(cases)} judge responses to {args.out}")


if __name__ == "__main__":
    main()
