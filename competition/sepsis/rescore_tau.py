"""Rescore saved judge_eval replies.jsonl at other P(veto) thresholds, on CPU.

REPLIES_DIR=<dir of {base,trained}-s{0,1,2}.jsonl> python competition/sepsis/rescore_tau.py 0.5 0.6
"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "competition/sepsis")
import judge_eval as J

D = Path(os.environ["REPLIES_DIR"])  # holds {base,trained}-s{0,1,2}.jsonl copied from each judge_eval --out replies.jsonl

def setup(seed):
    picked, frame = J.sample_unit_B("typical_B", 3000, seed)
    scr = J.HERE / "models" / "signature-clean"
    meta = json.loads((scr / "meta.json").read_text(encoding="utf-8"))
    starts, ends = J.patient_groups(frame["pid"]); sizes = ends - starts
    row = np.arange(len(frame)) - np.repeat(starts, sizes)
    f = J.signature_columns(frame, row); med = meta.get("medians") or {}
    x = np.column_stack([f[n] for n in meta["features"]])
    x = np.where(np.isnan(x), [med.get(n, np.nan) for n in meta["features"]], x)
    gain = J.lgbm_predict(scr / "model.txt", x)
    prob = 1 / (1 + np.exp(-(gain - meta["threshold"]) / meta["scale"])); alarm = gain >= meta["threshold"]
    labels = frame["SepsisLabel"]
    first = np.minimum.reduceat(np.where(labels == 1, row, np.inf), starts)
    keep = row <= np.repeat(first - J.DT_OPTIMAL, sizes) + J.DT_LATE
    hours = np.rec.fromarrays([frame["pid"][keep], frame["ICULOS"][keep], labels[keep],
        np.repeat(np.isfinite(first), sizes)[keep], np.repeat(picked["first_label_hour"] + 6, sizes)[keep]],
        names=["pid", "cut", "SepsisLabel", "septic", "onset"])
    return hours, prob[keep], alarm[keep], J.sirs_flags_hourly(frame)[keep]

OUT = os.environ.get("RESCORE_OUT")  # optional: write judge_eval-style summaries for each tag, tau, seed


def summarize(tag, tau, seed, hours, prob, alarm, sirs, pv, rows):
    veto = np.zeros(len(hours), bool)
    veto[rows] = pv >= tau
    kept = alarm & ~veto
    r = J.official_score(hours, np.where(kept, 0.5 + prob / 2, prob / 2), kept) | J.clinical_metrics(hours, kept, sirs)
    if OUT:
        scr = J.official_score(hours, prob, alarm) | J.clinical_metrics(hours, alarm, sirs)
        Path(OUT).mkdir(parents=True, exist_ok=True)
        (Path(OUT) / f"judge-{tag}-tau{tau}-s{seed}.json").write_text(json.dumps(
            {"source": f"rescored from saved replies ({tag}-s{seed})", "seed": seed, "unit": "typical_B", "n_patients": 3000,
             "tau": tau, "vetoes": int(veto.sum()), "screener_alone": scr, "veto_pipeline": r}, indent=1) + "\n", encoding="utf-8")
    return r


taus = [float(t) for t in sys.argv[1:]] or [0.5, 0.55, 0.6, 0.62, 0.64, 0.66, 0.68, 0.7, 0.75]
tags = os.environ.get("TAGS", "base,trained").split(",")
res = {}
for seed in (0, 1, 2):
    hours, prob, alarm, sirs = setup(seed)
    rows = np.flatnonzero(alarm)
    for tag in tags:
        rep = {json.loads(l)["case_id"]: json.loads(l) for l in open(D / f"{tag}-s{seed}.jsonl")}
        pv = np.array([rep[f"{hours.pid[i]}@h{hours.cut[i]}"]["p_veto"] or 0.0 for i in rows])
        for tau in taus:
            r = summarize(tag, tau, seed, hours, prob, alarm, sirs, pv, rows)
            res[(tag, tau, seed)] = (r["official_utility"], r["any_alarm_by_onset+3"], r["false_alarms_per_patient_day"])
    print("seed", seed, "done", flush=True)

print(f"{'arm':>8} {'tau':>5} | util s0 s1 s2 | mean | onset+3 | FA/pd")
for key in sorted({(t, tau) for t, tau, _ in res}):
    v = [res[key + (s,)] for s in (0, 1, 2)]
    u = [x[0] for x in v]
    print(f"{key[0]:>8} {key[1]:>5} | {u[0]:.4f} {u[1]:.4f} {u[2]:.4f} | {np.mean(u):.4f} | {np.mean([x[1] for x in v]):.3f} | {np.mean([x[2] for x in v]):.2f}")
