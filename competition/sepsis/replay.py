"""Task J: hour-by-hour replay on hospital B. XGBoost scores every hour of each stay; at each hour it alarms, the LLM
keeps or vetoes ("snoozes") the alarm. A patient is alarmed at the first kept alarm.

Sample: every septic B patient plus --n-controls non-septic ones (seeded). Hours run from 6 (the shortest chart the
XGBoost saw in training) to the end of the stay, or to onset + 3 h for a septic patient (onset = first SepsisLabel
hour + 6, the challenge's convention). Timing as in the 2019 challenge: a first kept alarm from 12 h before to 3 h
after onset is a detection; earlier is an early alarm (no credit); none by onset + 3 h is a miss.

  python competition/sepsis/replay.py stage --out data/j-replay            # hours.csv + replay-prompts.jsonl
  python competition/sepsis/replay.py score --out data/j-replay --results competition/results/j-replay/replay.json \
      sft=<out.jsonl> grpo=<out.jsonl> [--gate grpo=0.93 ...]
Replies (veto_vllm.py out.jsonl) carry case_id "<pid>@h<hour>", alarm (keep) and p_veto.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from stage_2019 import HERE, MEASURED, MIN_CUT_H, WINDOW_H, render
from veto_data import prompt

EARLY_H, LATE_H = 12, 3  # credit window: onset - 12 h .. onset + 3 h
B_NON_SEPTIC = 20000 - 1142  # hospital B's non-septic patients, to reweight the sampled controls to B's mix


def hourly_features(frame):
    """Values-only features (xgb_values.feature_columns) at every hour of every stay, vectorized: the 24 h window
    (hour - 24, hour] is the last 24 rows because each stay's rows are consecutive hours."""
    g = frame.groupby("pid", sort=False)[MEASURED]
    roll = g.rolling(WINDOW_H, min_periods=1)
    out = {}
    for stat in ("min", "max", "mean"):
        part = getattr(roll, stat)().reset_index(level=0, drop=True)
        out |= {f"{stat}_{c}": part[c] for c in MEASURED}
    last = g.ffill(limit=WINDOW_H - 1)
    out |= {f"last_{c}": last[c] for c in MEASURED}
    feats = pd.DataFrame(out, index=frame.index)
    feats["age"], feats["sex"], feats["cut"] = frame.Age, frame.Gender, frame.ICULOS
    feats["pid"] = frame.pid
    return feats


def stage(args):
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    model = xgb.XGBClassifier()
    model.load_model(Path(args.meta).with_name("model.json"))
    patients = pd.read_csv(HERE / "data" / "ch2019-patients.csv")
    b = patients[patients.set == "B"]
    controls = sorted(b[b.septic == 0].pid)
    random.Random(args.seed).shuffle(controls)
    picked = b[b.septic.eq(1) | b.pid.isin(controls[: args.n_controls])].set_index("pid")
    frame = pd.read_parquet(HERE / "data" / "ch2019-setB.parquet")
    frame = frame[frame.pid.isin(picked.index)].sort_values(["pid", "ICULOS"]).reset_index(drop=True)
    feats = hourly_features(frame)
    cols = meta["features"]
    medians = pd.Series(meta["medians"])
    feats["score"] = model.predict_proba(feats[cols].fillna(medians))[:, 1]
    onset = (picked.first_label_hour + 6).reindex(feats.pid).to_numpy()
    feats["septic"] = picked.septic.reindex(feats.pid).to_numpy()
    feats["onset"] = onset
    end = np.where(feats.septic == 1, onset + LATE_H, np.inf)
    hours = feats[(feats.cut >= MIN_CUT_H) & (feats.cut <= end)].copy()
    hours["alarm"] = hours.score >= meta["threshold"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hours[["pid", "cut", "septic", "onset", "score", "alarm"]].to_csv(out / "hours.csv", index=False)
    stays = dict(iter(frame.groupby("pid")))
    with open(out / "replay-prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in hours[hours.alarm].itertuples():
            stay = stays[r.pid]
            chart = render(stay, int(r.cut), float(stay.Age.iloc[0]), int(stay.Gender.iloc[0]))
            row = {"case_id": f"{r.pid}@h{int(r.cut)}", "prompt": prompt(chart, r.score, meta["threshold"])}
            f.write(json.dumps(row) + "\n")
    septic = hours.groupby("pid").septic.first()
    stats = {"patients": len(septic), "septic": int(septic.sum()), "hours": len(hours),
             "alarm_hours": int(hours.alarm.sum()), "septic_without_hours": int(picked.septic.sum() - septic.sum()),
             "threshold": meta["threshold"]}  # fmt: skip
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats))


def replay_metrics(hours, kept):
    """Patient-level replay metrics. hours: hours.csv frame; kept: bool array, the alarm stands at that hour."""
    h = hours.assign(kept=kept)
    first = h[h.kept].groupby("pid").cut.min()
    pts = h.groupby("pid").agg(septic=("septic", "first"), onset=("onset", "first"), hours=("cut", "size"))
    pts["first"] = first.reindex(pts.index)
    sep, non = pts[pts.septic == 1], pts[pts.septic == 0]
    lead = sep.onset - sep["first"]
    detected = lead.between(-LATE_H, EARLY_H)
    early = lead > EARLY_H
    # false-alarm hours: kept alarms on non-septic stays, and on septic stays more than 12 h before onset
    sep_h = h[h.septic == 1]
    early_hours = int((sep_h.kept & (sep_h.onset - sep_h.cut > EARLY_H)).sum())
    non_hours = int(h[h.septic == 0].kept.sum())
    non_days = non.hours.sum() / 24
    scale = B_NON_SEPTIC / max(1, len(non))  # sampled controls -> all of B's non-septic patients
    alerts = non_hours * scale + early_hours + int(detected.sum())  # every kept alarm hour up to the detection
    return {
        "septic": len(sep),
        "non_septic": len(non),
        "sensitivity": round(float(detected.mean()), 4),
        "early_alarm_share": round(float(early.mean()), 4),
        "any_alarm_by_onset+3": round(float(sep["first"].notna().mean()), 4),
        "median_lead_h": float(lead[detected].median()) if detected.any() else None,
        "false_alarm_hours_per_non_septic_patient": round(non_hours / max(1, len(non)), 3),
        "false_alarms_per_patient_day": round(non_hours / non_days, 3),
        "non_septic_ever_alarmed": round(float(non["first"].notna().mean()), 4),
        "alerts_per_true_case_B_mix": round(alerts / max(1, int(detected.sum())), 2),
        "kept_alarm_hours": int(h.kept.sum()),
    }


def score(args):
    out = Path(args.out)
    hours = pd.read_csv(out / "hours.csv")
    keys = hours.pid + "@h" + hours.cut.astype(str)
    gates = dict(g.split("=", 1) for g in args.gate)
    report = {"xgb_alone": replay_metrics(hours, hours.alarm.to_numpy())}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        replies = {
            (r := json.loads(x))["case_id"]: r for x in Path(path).read_text(encoding="utf-8").splitlines() if x
        }
        missing = [k for k, a in zip(keys, hours.alarm, strict=True) if a and k not in replies]
        if missing:
            raise ValueError(f"{name}: no reply for {len(missing)} alarm hours, e.g. {missing[0]}")
        # an unreadable reply keeps the alarm (no veto without a reason), as in veto.py
        veto = np.array(
            [a and replies[k]["ok"] and not replies[k]["alarm"] for k, a in zip(keys, hours.alarm, strict=True)]
        )
        # a veto is wrong when it silences a septic patient inside the credit window
        in_window = ((hours.septic == 1) & (hours.onset - hours.cut <= EARLY_H)).to_numpy()
        vetoes = {"vetoes": int(veto.sum()), "vetoes_wrong": int((veto & in_window).sum())}
        report[f"{name}_veto"] = replay_metrics(hours, hours.alarm.to_numpy() & ~veto) | vetoes
        if name in gates:
            tau = float(gates[name])
            gated = np.array([a and replies[k]["p_veto"] >= tau for k, a in zip(keys, hours.alarm, strict=True)])
            report[f"{name}_gated_veto"] = replay_metrics(hours, hours.alarm.to_numpy() & ~gated) | {
                "threshold": tau, "vetoes": int(gated.sum()), "vetoes_wrong": int((gated & in_window).sum())}  # fmt: skip
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stage")
    st.add_argument("--out", required=True)
    st.add_argument("--meta", default=str(HERE / "models" / "xgb-values" / "meta.json"))
    st.add_argument("--n-controls", type=int, default=2000)
    st.add_argument("--seed", type=int, default=0)
    sc = sub.add_parser("score")
    sc.add_argument("--out", required=True)
    sc.add_argument("--results", required=True)
    sc.add_argument("--gate", nargs="*", default=[], help="name=p_veto threshold: veto only at or above it")
    sc.add_argument("runs", nargs="*", help="name=out.jsonl")
    args = ap.parse_args()
    stage(args) if args.cmd == "stage" else score(args)


if __name__ == "__main__":
    main()
