"""Task H: the veto design. XGBoost decides; the LLM is consulted only on XGBoost's alarms and may only veto them.

Scores a scored eval (eval_vllm.py's out.jsonl, records carrying xgb_alarm) under the veto rule: the final decision
is an alarm when XGBoost alarms and the reply does not hold. An unreadable reply keeps the alarm (no veto without a
reason). A run may hold replies for XGBoost's alarms only (the veto prompt of veto_data.py): every other chart of
--charts then holds without a reply, and only the veto rule is scored. Slices: every (set, mix), plus "sirs" (charts
meeting SIRS >= 2 on their latest values, the sepsis-mimic slice) within each mix.

  python competition/sepsis/veto.py --charts data/f-fold/fold/eval-B.jsonl \
      --out competition/results/h-veto/offline.json \
      base=competition/results/f-fold/gpt-oss-20b/eval-base/out.jsonl \
      trained=competition/results/f-fold/gpt-oss-20b/eval-trained/out.jsonl
"""

import argparse
import json
from pathlib import Path

from baselines import sirs_alarm
from board import summarize
from reward import is_septic


def vetoed(records):
    """The records with alarm set by the veto rule, and veto counts."""
    final, vetoes, right = [], 0, 0
    for r in records:
        veto = r["xgb_alarm"] and r["ok"] and not r["alarm"]
        vetoes += veto
        right += veto and not is_septic(r["label"], r["hbo"])
        final.append(r | {"ok": True, "alarm": r["xgb_alarm"] and not veto})
    return final, {"xgb_alarms": sum(r["xgb_alarm"] for r in records), "vetoes": vetoes, "vetoes_right": right,
                   "vetoes_wrong": vetoes - right}  # fmt: skip


def slices(records, sirs):
    out = {}
    for r in records:
        for mix in r["mix"]:
            out.setdefault(f"{r['set']}/{mix}", []).append(r)
            if sirs[r["case_id"]]:
                out.setdefault(f"{r['set']}/{mix}/sirs", []).append(r)
    return out


def metrics(rows):
    keep = ("n", "n_septic", "score_v6", "sensitivity", "false_alarm_rate")
    return {k: v for k, v in summarize(rows).items() if k in keep}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--charts", required=True, help="eval jsonl with case_id, chart and xgb_alarm (xgb_values.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+", help="name=out.jsonl")
    args = ap.parse_args()
    charts = [json.loads(line) for line in Path(args.charts).read_text(encoding="utf-8").splitlines() if line]
    sirs = {c["case_id"]: sirs_alarm(c["chart"]) for c in charts}
    unconsulted = {c["case_id"]: {k: c[k] for k in ("case_id", "set", "mix", "label", "hbo", "xgb", "xgb_alarm")}
                   | {"ok": True, "alarm": False} for c in charts}  # fmt: skip
    report = {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        replies = {(r := json.loads(x))["case_id"]: r for x in Path(path).read_text(encoding="utf-8").splitlines() if x}
        if any(c["xgb_alarm"] and c["case_id"] not in replies for c in charts):
            raise ValueError(f"{name}: no reply for some charts XGBoost alarmed on")
        partial = len(replies) < len(charts)
        records = [replies.get(c["case_id"], unconsulted[c["case_id"]]) for c in charts]
        for key, rows in sorted(slices(records, sirs).items()):
            final, counts = vetoed(rows)
            entry = report.setdefault(key, {})
            entry.setdefault("xgb_alone", metrics([r | {"ok": True, "alarm": r["xgb_alarm"]} for r in rows]))
            entry.setdefault("sirs_rule", metrics([r | {"ok": True, "alarm": sirs[r["case_id"]]} for r in rows]))
            if not partial:
                entry[f"{name}_alone"] = metrics(rows)
            entry[f"{name}_veto"] = metrics(final) | counts
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
