"""Turn staged sepsis charts (PhysioNet/CinC Challenge 2019, open data) into Halo online-GRPO rows.

Input rows: {case_id, chart, label, hbo[, pair]}. Output rows: {case_id, prompt: [system, user], answer}, where
answer is the JSON {"label", "hbo"} that reward.py reads. The model is never told the task is about sepsis.

  python competition/sepsis/build_dataset.py <in.jsonl> <out.jsonl> [--max-chart-chars 5000]
"""

import argparse
import json

SYSTEM = """You are the ICU physician covering this patient right now, at the last hour shown. You see only the
chart below: bedside vital signs and lab results, timed in hours since ICU admission. Each lab appears when its
result came back, not when it was drawn. There are no notes, medication lists or culture results. Decide as you
would on a real shift, using only this chart."""
TASK = """Return:
1. differential: up to 5 explanations for this patient's current state, each with a probability (integer
   percent). The probabilities must add up to 100. "No new acute problem" is an allowed explanation.
2. action: what you would do now, one of
   watch     continue current care
   recheck   repeat vitals and selected labs within 2 hours
   workup    targeted tests now (for example cultures, imaging, specific labs)
   treat     start a specific treatment now
   escalate  urgent bedside review, resuscitation or organ support
3. tests: up to 3 tests that would best tell apart the problems in your differential.
4. treatment: if action is treat or escalate, what you would start; otherwise an empty string.
5. reason: one or two sentences.

Answer with one JSON object only, no other text, with keys differential (list of {name, probability}), action (one
of watch, recheck, workup, treat, escalate), tests (list of strings), treatment (string) and reason (string)."""


def messages(chart):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{TASK}\n\n<chart>\n{chart}\n</chart>"}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument("--max-chart-chars", type=int, default=0, help="drop longer charts (0 keeps all)")
    args = parser.parse_args()
    kept = dropped = septic = 0
    with open(args.source, encoding="utf-8") as src, open(args.out, "w", encoding="utf-8") as out:
        for line in src:
            row = json.loads(line)
            if args.max_chart_chars and len(row["chart"]) > args.max_chart_chars:
                dropped += 1
                continue
            answer = json.dumps({"label": int(row["label"]), "hbo": row.get("hbo")})
            out.write(json.dumps({"case_id": row["case_id"], "prompt": messages(row["chart"]), "answer": answer}) + "\n")
            kept += 1
            septic += int(row["label"])
    print(f"{args.out}: {kept} rows ({septic} septic), {dropped} over the chart limit dropped")


if __name__ == "__main__":
    main()
