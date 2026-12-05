"""Task K: the confidence-gated veto. The model vetoes only when P(veto) >= tau; tau is the lowest threshold whose
vetoes reach --precision on hospital A (the veto SFT's validation charts, unseen in SFT and GRPO), then applied
unchanged to B.

  python competition/sepsis/gate.py --a-val a-val.jsonl --b-snap b-snap.jsonl --charts data/i-veto/eval-veto-B.jsonl \
      --name grpo --out competition/results/k-gate

Writes <out>/<name>-threshold.json and <out>/<name>-{ungated,gated}-B.jsonl (veto.py's record form) for veto.py.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def tune(rows, precision, min_vetoes):
    """The lowest tau whose vetoes (p_veto >= tau) are at least `precision` right on A, with at least min_vetoes."""
    p = np.array([r["p_veto"] if r["p_veto"] is not None else 0.0 for r in rows])
    right = np.array([not r["label_keep"] for r in rows])
    curve = []
    for tau in np.unique(p)[::-1]:  # every distinct P(veto) on A, highest first: the exact cut points
        vetoed = p >= tau
        n = int(vetoed.sum())
        curve.append(
            {
                "tau": math.floor(float(tau) * 1e6) / 1e6,
                "vetoes": n,
                "precision": round(float(right[vetoed].mean()), 4) if n else None,
            }
        )
    ok = [c for c in curve if c["vetoes"] >= min_vetoes and c["precision"] >= precision]
    return (ok[-1] if ok else None), curve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a-val", required=True)
    ap.add_argument("--b-snap", required=True)
    ap.add_argument("--charts", required=True, help="eval-veto-B.jsonl: the B charts XGBoost alarmed on")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--precision", type=float, default=0.95)
    ap.add_argument("--min-vetoes", type=int, default=20)
    args = ap.parse_args()
    a = load(args.a_val)
    pick, curve = tune(a, args.precision, args.min_vetoes)
    if pick is None:
        raise SystemExit(f"{args.name}: no threshold reaches {args.precision} veto precision on A")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ungated = sum(r["ok"] and not r["alarm"] for r in a)
    tau = pick["tau"]
    summary = {"tau": tau, "a_gated_vetoes": pick["vetoes"], "a_gated_precision": pick["precision"], "a_val": len(a), "a_true_alarms": sum(r["label_keep"] for r in a),
               "a_ungated_vetoes": ungated, "a_ungated_precision": round(sum(r["ok"] and not r["alarm"] and not r["label_keep"] for r in a) / max(1, ungated), 4),
               "a_missing_p_veto": sum(r["p_veto"] is None for r in a), "curve": curve}  # fmt: skip
    (out / f"{args.name}-threshold.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    replies = {r["case_id"]: r for r in load(args.b_snap)}
    keep = ("case_id", "set", "mix", "label", "hbo", "xgb", "xgb_alarm")
    for kind in ("ungated", "gated"):
        with open(out / f"{args.name}-{kind}-B.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for c in load(args.charts):
                r = replies[c["case_id"]]
                veto = (r["p_veto"] or 0.0) >= tau if kind == "gated" else r["ok"] and not r["alarm"]
                f.write(
                    json.dumps({k: c[k] for k in keep} | {"ok": True, "alarm": not veto, "p_veto": r["p_veto"]}) + "\n"
                )
    print(json.dumps({k: v for k, v in summary.items() if k != "curve"}))


if __name__ == "__main__":
    main()
