"""Turn staged sepsis charts (PhysioNet/CinC Challenge 2019, open data) into case-stream rows for Halo.

A row is one step of a stream: k earlier patients whose outcomes are now known (k in 0, 2, 4, 6, 8, two cases
resolving at a time), then the chart of the patient being covered now. The model answers for that patient only.
At k = 0 the prompt is the original single-chart prompt, which never says the task is about sepsis.

Input rows: {case_id: "<patient>@m<stage>", chart, label, hbo[, pair]}. Output rows:
{case_id, k, prompt: [system, user], answer}, where answer is the JSON {"label", "hbo"} that reward.py reads.

  train: query charts balanced to --septic-frac (v4: 50%), k drawn uniformly per row, examples drawn from the
         same balanced pool, never the query's own patient, each patient at most once per row.
  eval:  every chart at every k in --ks, with one fixed ordered list of 8 example patients per chart (never the
         chart's own patient or its matched pair), so the examples at k = 4 are the ones at k = 2 plus two more.

  python competition/sepsis/build_dataset.py train <train.jsonl> data/sepsis/streams-train.jsonl
  python competition/sepsis/build_dataset.py eval  <dev73.jsonl>  data/sepsis/streams-dev73.jsonl
"""

import argparse
import json
import random
from collections import defaultdict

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
EARLIER = """Before your shift, these earlier patients from the same unit were seen at a similar point in their
stay. Their outcomes are now known. They are listed oldest first."""
KS = (0, 2, 4, 6, 8)


def patient(row):
    return row["case_id"].split("@")[0]


def outcome(row):
    if not row["label"]:
        return "Outcome: this patient did not develop sepsis during the ICU stay."
    hours = row.get("hbo") or 0
    when = "at the last hour shown" if hours == 0 else f"{hours} hours after the last hour shown"
    return f"Outcome: this patient developed sepsis {when}."


def messages(chart, examples=()):
    parts = []
    if examples:
        cases = [
            f'<case n="{i}">\n<chart>\n{ex["chart"]}\n</chart>\n{outcome(ex)}\n</case>'
            for i, ex in enumerate(examples, 1)
        ]
        parts.append(EARLIER + "\n\n" + "\n\n".join(cases))
    parts.append(TASK)
    parts.append(f"{'The patient you are covering now:' if examples else ''}\n<chart>\n{chart}\n</chart>".lstrip())
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


def output_row(query, k, examples):
    answer = json.dumps({"label": int(query["label"]), "hbo": query.get("hbo")})
    return {"case_id": query["case_id"], "k": k, "prompt": messages(query["chart"], examples), "answer": answer}


def balance(rows, septic_frac, rng):
    """Subsample the majority class to septic_frac (the v4 fix for the collapse to always-recheck)."""
    pos = [r for r in rows if r["label"]]
    neg = [r for r in rows if not r["label"]]
    n_neg = min(len(neg), round(len(pos) * (1 - septic_frac) / septic_frac))
    n_pos = min(len(pos), round(n_neg * septic_frac / (1 - septic_frac)))
    picked = rng.sample(pos, n_pos) + rng.sample(neg, n_neg)
    rng.shuffle(picked)
    return picked


def draw_examples(by_patient, exclude, n, rng):
    """n charts from n different patients, none in exclude, one random stage each, oldest first."""
    candidates = [p for p in by_patient if p not in exclude]
    return [rng.choice(by_patient[p]) for p in rng.sample(candidates, n)]


def build_train(rows, args, rng):
    queries = balance(rows, args.septic_frac, rng) if args.septic_frac else rows
    by_patient = defaultdict(list)
    for r in queries:
        if len(r["chart"]) <= args.max_example_chars:
            by_patient[patient(r)].append(r)
    for query in queries:
        k = rng.choice(args.ks)
        yield output_row(query, k, draw_examples(by_patient, {patient(query)}, k, rng))


def build_eval(rows, args, rng):
    pair_of = {patient(r): r.get("pair") for r in rows}
    by_patient = defaultdict(list)
    for r in rows:
        if len(r["chart"]) <= args.max_example_chars:
            by_patient[patient(r)].append(r)
    for query in rows:
        # The matched partner's outcome would give the query's label away (each pair holds one case, one control).
        exclude = {p for p, pair in pair_of.items() if pair and pair == query.get("pair")} | {patient(query)}
        examples = draw_examples(by_patient, exclude, max(args.ks), rng)
        for k in args.ks:
            yield output_row(query, k, examples[:k])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "eval"])
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument(
        "--ks",
        type=lambda s: tuple(int(k) for k in s.split(",")),
        default=KS,
        help="example counts, comma-separated (default 0,2,4,6,8)",
    )
    parser.add_argument("--max-chart-chars", type=int, default=5000, help="drop longer query charts (0 keeps all)")
    parser.add_argument("--max-example-chars", type=int, default=3500, help="longest chart used as an example")
    parser.add_argument("--septic-frac", type=float, default=0.5, help="train only: septic share; 0 = natural mix")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    with open(args.source, encoding="utf-8") as src:
        rows = [json.loads(line) for line in src]
    dropped = sum(1 for r in rows if args.max_chart_chars and len(r["chart"]) > args.max_chart_chars)
    if args.mode == "train":
        rows = [r for r in rows if not args.max_chart_chars or len(r["chart"]) <= args.max_chart_chars]
    else:
        dropped = 0  # the eval set is fixed: every chart is scored
    build = build_train if args.mode == "train" else build_eval
    counts, septic = defaultdict(int), 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as out:
        for row in build(rows, args, rng):
            out.write(json.dumps(row) + "\n")
            counts[row["k"]] += 1
            septic += json.loads(row["answer"])["label"]
    total = sum(counts.values())
    print(
        f"{args.out}: {total} rows ({septic} septic), by k {dict(sorted(counts.items()))}, "
        f"{dropped} charts over the chart limit dropped"
    )


if __name__ == "__main__":
    main()
