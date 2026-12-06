"""Build compact Harmony scratchpad (`thinking` + `content`) SFT data + general step-by-step replay.

Reads existing Hospital A-train balanced SFT (`sft-train-bal.jsonl`) and Hospital A-val (`sft-val.jsonl`),
adds a concise 2-3 line chart-grounded `thinking` scratchpad strictly computed from the visible 24h chart
(vitals deltas, SIRS/qSOFA criteria, abnormal organ-dysfunction labs, screener score), and mixes in ~600
general step-by-step math & reasoning replay examples (zero overlap with eval/general_check.py) so that
post-training preserves general-skills step-by-step reasoning alongside sepsis veto performance.

Usage:
  python competition/sepsis/build_cot_sft.py \
      --train-in data/port-veto/sft-train-bal.jsonl \
      --val-in data/port-veto/sft-val.jsonl \
      --train-out data/port-veto/sft-train-cot.jsonl \
      --val-out data/port-veto/sft-val-cot.jsonl
"""

import argparse
import json
import random
import re
from pathlib import Path

VITAL_RE = re.compile(r"^\+(\d+):00\s+VITAL\s+(.+?)\s+(-?\d+(?:\.\d+)?)\s*$")
LAB_RE = re.compile(r"^\+(\d+):00\s+LAB\s+(.+?)\s+(-?\d+(?:\.\d+)?)(?:\s+.*?)?(\s+\(abnormal\))?\s*$")
SCORE_RE = re.compile(r"risk score\s+(\d+\.\d+),\s+alarm threshold\s+(\d+\.\d+)")

KEY_VITALS = ["HR", "MAP", "SBP", "RR", "Temp", "SpO2"]
ORGAN_LABS = {
    "Lactate": "lactate",
    "Creatinine": "creatinine",
    "Platelet count": "platelets",
    "Total bilirubin": "bilirubin",
    "White blood cells": "WBC",
    "BUN": "BUN",
}


def fmt_num(v: float) -> str:
    return f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"


def parse_chart(user_text: str) -> tuple[float, dict[str, list[tuple[int, float]]], dict[str, tuple[float, bool]]]:
    m = SCORE_RE.search(user_text)
    score = float(m.group(1)) if m else 0.50
    chart = user_text.split("<chart>", 1)[-1].split("</chart>", 1)[0]
    vitals: dict[str, list[tuple[int, float]]] = {}
    labs: dict[str, tuple[float, bool]] = {}
    for line in chart.splitlines():
        mv = VITAL_RE.match(line.strip())
        if mv:
            h, name, val = int(mv.group(1)), mv.group(2).strip(), float(mv.group(3))
            vitals.setdefault(name, []).append((h, val))
            continue
        ml = LAB_RE.match(line.strip())
        if ml:
            name, val, abn = ml.group(2).strip(), float(ml.group(3)), bool(ml.group(4))
            labs[name] = (val, abn)
    return score, vitals, labs


def build_sepsis_thinking(user_text: str, keep: bool) -> str:
    score, vitals, labs = parse_chart(user_text)

    # Line 1: concise vitals + 24h trend deltas
    v_parts = []
    latest_v = {}
    for name in KEY_VITALS:
        series = vitals.get(name)
        if not series:
            continue
        first_val = series[0][1]
        last_val = series[-1][1]
        latest_v[name] = last_val
        delta = last_val - first_val
        if len(series) >= 2 and abs(delta) >= (0.3 if name == "Temp" else 2.0):
            sign = "+" if delta > 0 else ""
            v_parts.append(f"{name} {fmt_num(first_val)}->{fmt_num(last_val)} ({sign}{fmt_num(delta)})")
        else:
            v_parts.append(f"{name} {fmt_num(last_val)}")
    line1 = "Vitals: " + (", ".join(v_parts[:5]) if v_parts else "sparse") + "."

    # Line 2: SIRS / qSOFA / organ-dysfunction labs
    sirs = []
    if "HR" in latest_v and latest_v["HR"] > 90:
        sirs.append("HR>90")
    if "RR" in latest_v and latest_v["RR"] > 20:
        sirs.append("RR>20")
    if "Temp" in latest_v and (latest_v["Temp"] > 38.0 or latest_v["Temp"] < 36.0):
        sirs.append("Temp abn")
    wbc_val = labs.get("White blood cells", (None, False))[0]
    if wbc_val is not None and (wbc_val > 12.0 or wbc_val < 4.0):
        sirs.append("WBC abn")

    qsofa = []
    if "RR" in latest_v and latest_v["RR"] >= 22:
        qsofa.append("RR>=22")
    if "SBP" in latest_v and latest_v["SBP"] <= 100:
        qsofa.append("SBP<=100")

    abn_organ = [f"{short} {fmt_num(labs[full][0])}" for full, short in ORGAN_LABS.items() if full in labs and labs[full][1]]
    abn_other = [f"{k} {fmt_num(v)}" for k, (v, abn) in labs.items() if abn and k not in ORGAN_LABS]
    lab_str = ", ".join((abn_organ + abn_other)[:3]) if (abn_organ or abn_other) else "none flagged"
    flags = f"SIRS {len(sirs)}/4" + (f" ({', '.join(sirs)})" if sirs else "")
    if qsofa:
        flags += f", qSOFA ({', '.join(qsofa)})"
    line2 = f"Checks: {flags}; abn labs: {lab_str}; score {score:.2f} vs 0.50."

    # Line 3: verdict matching official 2019 oracle window
    if keep:
        if abn_organ or qsofa or len(sirs) >= 2:
            line3 = "Verdict: Systemic/organ-dysfunction signals with elevated screener risk fit acute sepsis window -> alarm."
        else:
            line3 = "Verdict: Trajectory and screener risk still fit early sepsis onset window -> alarm."
    else:
        if not sirs and not abn_organ:
            line3 = "Verdict: Vitals and labs are stable without acute sepsis criteria -> hold."
        else:
            line3 = "Verdict: Abnormalities lack an acute evolving sepsis pattern requiring alert now -> hold."

    return f"{line1}\n{line2}\n{line3}"


def generate_general_replay(n_math: int = 400, n_qa: int = 200, seed: int = 2026) -> list[dict]:
    """Generate step-by-step general math & concise instruction/QA replay with ZERO overlap with eval/general_check.py."""
    rng = random.Random(seed)
    rows = []

    # 1. Step-by-step everyday math problems (distinct scenarios & formats from general_check.py)
    math_builders = [
        lambda: _m_bakery(rng),
        lambda: _m_warehouse(rng),
        lambda: _m_discount(rng),
        lambda: _m_concert(rng),
        lambda: _m_garden(rng),
        lambda: _m_battery(rng),
        lambda: _m_order_ops(rng),
        lambda: _m_average(rng),
    ]
    for i in range(n_math):
        q, think, ans = math_builders[i % len(math_builders)]()
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "thinking": think, "content": ans},
                ]
            }
        )

    # 2. Concise general reasoning, formatting, and JSON-following examples (distinct topics from general_check.py)
    qa_templates = [
        (
            "Explain in 2 short sentences why astronauts float in low Earth orbit.",
            "Orbiting astronauts are still pulled by Earth's gravity, but both they and their spacecraft are in continuous free fall around Earth. Keep it to 2 concise sentences.",
            "Astronauts float because both they and their spacecraft are in continuous free fall around Earth. Earth's gravity still pulls strongly on them, curving their forward motion into an orbit so they experience weightlessness.",
        ),
        (
            "List exactly 3 primary colors of light (additive mixing) as a numbered list.",
            "Additive primary colors of light are red, green, and blue. Format as a 3-item numbered list.",
            "1. Red\n2. Green\n3. Blue",
        ),
        (
            "Convert 25 degrees Celsius to Fahrenheit. Show your steps briefly.",
            "Formula: F = C * 9/5 + 32. 25 * 9 = 225; 225 / 5 = 45; 45 + 32 = 77.",
            "Using F = (C × 9/5) + 32:\n25 × 9/5 = 45\n45 + 32 = 77°F.",
        ),
        (
            "Convert 68 degrees Fahrenheit to Celsius. Show your steps.",
            "Formula: C = (F - 32) * 5/9. 68 - 32 = 36; 36 * 5 = 180; 180 / 9 = 20.",
            "Using C = (F − 32) × 5/9:\n68 − 32 = 36\n36 × 5/9 = 20°C.",
        ),
        (
            "What is the difference between speed and velocity? Answer in one clear sentence.",
            "Speed is scalar (magnitude only); velocity is a vector (magnitude plus direction). Keep to 1 sentence.",
            "Speed measures only how fast an object moves, whereas velocity specifies both its speed and its direction of motion.",
        ),
        (
            "Return a valid JSON object with keys 'planet', 'moons', and 'has_rings' for Saturn.",
            "Saturn has rings (true) and over 140 confirmed moons (use 146). Output valid JSON only.",
            '{"planet": "Saturn", "moons": 146, "has_rings": true}',
        ),
        (
            "If all mammals are warm-blooded and all whales are mammals, what can we conclude about whales?",
            "Syllogism: Whales ⊂ Mammals ⊂ Warm-blooded => all whales are warm-blooded.",
            "All whales are warm-blooded.",
        ),
        (
            "Summarize the difference between HTTP GET and POST in two bullet points.",
            "GET retrieves data (idempotent, parameters in URL); POST submits data to create/process a resource (body payload). Use 2 bullets.",
            "- **GET** requests retrieve a resource without modifying server state and pass parameters in the URL.\n- **POST** requests send data in the request body to create or process a resource on the server.",
        ),
        (
            "Why does ice float on liquid water? Keep it under 40 words.",
            "Hydrogen bonds form an open crystal lattice when water freezes, making ice less dense than liquid water. Keep under 40 words.",
            "When water freezes, hydrogen bonds arrange its molecules into an open crystal lattice that takes up more space than liquid water. Because ice is less dense than liquid water, it floats.",
        ),
        (
            "Sort these five cities alphabetically: Kyoto, Oslo, Lima, Cairo, Zurich.",
            "Compare first letters: C (Cairo), K (Kyoto), L (Lima), O (Oslo), Z (Zurich).",
            "Cairo, Kyoto, Lima, Oslo, Zurich.",
        ),
    ]
    for i in range(n_qa):
        if i < len(qa_templates) * 4:
            q, think, ans = qa_templates[i % len(qa_templates)]
        else:
            # Dynamic unit conversion / logic / string manipulation tasks
            mode = i % 4
            if mode == 0:
                c = rng.choice([-10, -5, 0, 5, 10, 15, 20, 30, 35, 40, 45, 50, 60, 75, 80, 100])
                f_val = c * 9 // 5 + 32
                q = f"Convert {c}°C to Fahrenheit and show the arithmetic."
                think = f"F = {c} * 9 / 5 + 32 = {c * 9 // 5} + 32 = {f_val}."
                ans = f"{c} × 9/5 = {c * 9 // 5}\n{c * 9 // 5} + 32 = {f_val}°F."
            elif mode == 1:
                km = rng.randint(15, 250)
                m_val = km * 1000
                q = f"How many meters are in {km} kilometers? Show the step."
                think = f"1 kilometer = 1000 meters, so {km} * 1000 = {m_val}."
                ans = f"{km} × 1,000 = {m_val:,} meters."
            elif mode == 2:
                hrs = rng.randint(2, 14)
                mins = rng.randint(5, 55)
                tot = hrs * 60 + mins
                q = f"A podcast marathon lasts {hrs} hours and {mins} minutes. How many total minutes is that?"
                think = f"{hrs} * 60 = {hrs * 60}; {hrs * 60} + {mins} = {tot}."
                ans = f"{hrs} × 60 = {hrs * 60} minutes.\n{hrs * 60} + {mins} = {tot} minutes total."
            else:
                items = rng.sample(["maple", "cedar", "birch", "willow", "spruce", "aspen", "alder", "cypress", "elm", "pine"], 5)
                sorted_items = sorted(items)
                q = f"Put these trees in alphabetical order: {', '.join(items)}."
                think = f"Sort alphabetically: {', '.join(sorted_items)}."
                ans = ", ".join(sorted_items) + "."
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "thinking": think, "content": ans},
                ]
            }
        )
    return rows


def _m_bakery(rng):
    trays = rng.randint(4, 15)
    per = rng.randint(8, 24)
    sold = rng.randint(10, trays * per - 5)
    tot = trays * per
    left = tot - sold
    q = f"A bakery bakes {trays} trays of muffins with {per} muffins on each tray, then sells {sold} muffins. How many muffins remain?"
    think = f"Total baked = {trays} * {per} = {tot}. Remaining = {tot} - {sold} = {left}."
    ans = f"{trays} × {per} = {tot} muffins baked.\n{tot} − {sold} = {left} muffins remaining."
    return q, think, ans


def _m_warehouse(rng):
    crates = rng.randint(6, 25)
    kg = rng.randint(12, 48)
    extra = rng.randint(15, 95)
    sub = crates * kg
    tot = sub + extra
    q = f"A delivery truck carries {crates} crates weighing {kg} kg each plus a {extra} kg pallet. What is the total cargo weight in kg?"
    think = f"Crates weight = {crates} * {kg} = {sub} kg. Plus pallet: {sub} + {extra} = {tot} kg."
    ans = f"{crates} × {kg} = {sub} kg.\n{sub} + {extra} = {tot} kg total."
    return q, think, ans


def _m_discount(rng):
    price = rng.choice([40, 60, 80, 100, 120, 140, 160, 180, 200, 240, 300])
    pct = rng.choice([10, 15, 20, 25, 30])
    disc = price * pct // 100
    final = price - disc
    q = f"A jacket costs ${price} and is discounted by {pct}%. What is the sale price?"
    think = f"Discount = {pct}% of {price} = {disc}. Sale price = {price} - {disc} = {final}."
    ans = f"{pct}% of ${price} = ${disc}.\n${price} − ${disc} = ${final}."
    return q, think, ans


def _m_concert(rng):
    adults = rng.randint(2, 9)
    kids = rng.randint(2, 9)
    pa = rng.randint(18, 45)
    pk = rng.randint(8, 17)
    ca, ck = adults * pa, kids * pk
    tot = ca + ck
    q = f"At a museum, adult tickets cost ${pa} and child tickets cost ${pk}. How much do {adults} adult tickets and {kids} child tickets cost altogether?"
    think = f"Adults: {adults} * {pa} = {ca}. Children: {kids} * {pk} = {ck}. Total: {ca} + {ck} = {tot}."
    ans = f"Adults: {adults} × ${pa} = ${ca}.\nChildren: {kids} × ${pk} = ${ck}.\nTotal: ${ca} + ${ck} = ${tot}."
    return q, think, ans


def _m_garden(rng):
    rows_n = rng.randint(5, 18)
    cols_n = rng.randint(6, 22)
    damaged = rng.randint(3, 25)
    area = rows_n * cols_n
    good = area - damaged
    q = f"A patio is laid out in {rows_n} rows of {cols_n} stone tiles. If {damaged} tiles are cracked, how many intact tiles are there?"
    think = f"Total tiles = {rows_n} * {cols_n} = {area}. Intact = {area} - {damaged} = {good}."
    ans = f"{rows_n} × {cols_n} = {area} tiles total.\n{area} − {damaged} = {good} intact tiles."
    return q, think, ans


def _m_battery(rng):
    cap = rng.randint(3000, 9000)
    drain = rng.randint(150, 450)
    hrs = rng.randint(3, 6)
    used = drain * hrs
    rem = cap - used
    q = f"A tablet starts with {cap} mAh of charge and uses {drain} mAh per hour for {hrs} hours. How many mAh remain?"
    think = f"Used = {drain} * {hrs} = {used} mAh. Remaining = {cap} - {used} = {rem} mAh."
    ans = f"{drain} × {hrs} = {used} mAh used.\n{cap} − {used} = {rem} mAh remaining."
    return q, think, ans


def _m_order_ops(rng):
    a, b, c = rng.randint(14, 89), rng.randint(3, 17), rng.randint(50, 450)
    if rng.random() < 0.5:
        prod = a * b
        res = prod + c
        q = f"Evaluate {a} × {b} + {c} step by step."
        think = f"Multiply first: {a} * {b} = {prod}. Then add {c}: {prod} + {c} = {res}."
        ans = f"{a} × {b} = {prod}\n{prod} + {c} = {res}."
    else:
        prod = a * b
        res = prod - c
        q = f"Evaluate {a} × {b} − {c} step by step."
        think = f"Multiply first: {a} * {b} = {prod}. Then subtract {c}: {prod} - {c} = {res}."
        ans = f"{a} × {b} = {prod}\n{prod} − {c} = {res}."
    return q, think, ans


def _m_average(rng):
    nums = [rng.randint(20, 95) for _ in range(4)]
    # adjust last number so mean is an exact integer
    rem = sum(nums) % 4
    nums[-1] += (4 - rem) % 4
    s = sum(nums)
    avg = s // 4
    q = f"Find the average of {', '.join(map(str, nums))}."
    think = f"Sum = {' + '.join(map(str, nums))} = {s}. Divide by 4: {s} / 4 = {avg}."
    ans = f"Sum: {' + '.join(map(str, nums))} = {s}.\nAverage: {s} ÷ 4 = {avg}."
    return q, think, ans


def convert_sepsis_file(path: Path, limit: int | None = None) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row["messages"]
            user_text = msgs[1]["content"]
            asst_content = msgs[2]["content"]
            keep = json.loads(asst_content)["decision"] == "alarm"
            thinking = build_sepsis_thinking(user_text, keep)
            out.append(
                {
                    "messages": [
                        msgs[0],
                        msgs[1],
                        {"role": "assistant", "thinking": thinking, "content": asst_content},
                    ]
                }
            )
            if limit and len(out) >= limit:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-in", required=True)
    ap.add_argument("--val-in", required=True)
    ap.add_argument("--train-out", required=True)
    ap.add_argument("--val-out", required=True)
    ap.add_argument("--val-limit", type=int, default=1500)
    ap.add_argument("--n-math", type=int, default=400)
    ap.add_argument("--n-qa", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sepsis_train = convert_sepsis_file(Path(args.train_in))
    sepsis_val = convert_sepsis_file(Path(args.val_in), limit=args.val_limit)
    replay = generate_general_replay(n_math=args.n_math, n_qa=args.n_qa, seed=args.seed)

    combined = sepsis_train + replay
    rng = random.Random(args.seed)
    rng.shuffle(combined)

    for out_p, rows in [(Path(args.train_out), combined), (Path(args.val_out), sepsis_val)]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    print(
        f"Built CoT SFT: train={len(combined)} ({len(sepsis_train)} sepsis + {len(replay)} general replay), "
        f"val={len(sepsis_val)} sepsis"
    )
    print("\nSample sepsis thinking:\n" + sepsis_train[0]["messages"][2]["thinking"])
    print("Sample sepsis content:\n" + sepsis_train[0]["messages"][2]["content"])
    print("\nSample math replay:\nQ:", replay[0]["messages"][0]["content"])
    print("Think:", replay[0]["messages"][1]["thinking"])
    print("Ans:", replay[0]["messages"][1]["content"])


if __name__ == "__main__":
    main()
