"""Simulated ICU units (plan, "Evaluation design"): real hospital B patients resampled by the reasons units differ,
so each unit's septic rate shifts naturally. `sample_unit` (unit type + seed) is also the generator for fresh items.

`score`: every M system (official.predictions) on many draws per unit -> official 2019 utility, sensitivity, false
alarms per patient-day and alerts per nurse per shift. `stage-rate`: the LLM-alone prompts of a seeded patient
subset with "This unit's usual sepsis rate is about X%." added; `split-rate` turns the replies into one file per X.

  python competition/sepsis/units.py score --out data/m-official --results competition/results/units/units.json \
      llm:base=<replies> llm:d=<replies> veto:sft=<replies> veto:grpo=<replies>
  python competition/sepsis/units.py stage-rate --out data/m-official --rates 3 6 12
  python competition/sepsis/units.py split-rate --replies data/m-official/base-rate.jsonl
  python competition/sepsis/units.py score --out data/m-official --hours rate-hours.csv --results <json>       llm:none=data/m-official/base.jsonl llm:r3=data/m-official/base-rate-r3.jsonl ...
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from official import _best_mask, load_stays, official, predictions, utility_rows
from replay import EARLY_H, LATE_H
from stage_2019 import HERE

UNIT_WEIGHT = 4.0  # how many times more often a unit draws the patients it is weighted toward
NURSE_PATIENTS = 2  # ICU nurse-to-patient ratio 1:2
SHIFT_H = 12
UNITS = {  # unit: patients drawn UNIT_WEIGHT times more often (flu season: septic patients x2)
    "typical_B": lambda p: np.zeros(len(p), bool),
    "older": lambda p: (p.Age > 75).to_numpy(),
    "younger": lambda p: (p.Age < 50).to_numpy(),
    "surgical_heavy": lambda p: (p.Unit2 == 1).to_numpy(),
    "medical_heavy": lambda p: (p.Unit1 == 1).to_numpy(),
    "flu_season": lambda p: (p.septic == 1).to_numpy(),
}
RATE_LINE = "This unit's usual sepsis rate is about {x}%."


def patients(pids):
    """One row per patient: pid, septic, Age, Unit1 (MICU), Unit2 (SICU), and the weight that undoes the pool's own
    sampling (each class weighted to its count in all of hospital B)."""
    meta = pd.read_csv(HERE / "data" / "ch2019-patients.csv")
    b = meta[meta.set == "B"]
    first = load_stays("B", set(pids)).groupby("pid")[["Age", "Unit1", "Unit2"]].first()
    pool = b.set_index("pid").loc[sorted(set(pids)), ["septic"]].join(first).reset_index()
    in_b = b.septic.value_counts()
    in_pool = pool.septic.value_counts()
    pool["pool_weight"] = pool.septic.map(in_b / in_pool)
    return pool


def unit_weights(pool, unit):
    favored = UNITS[unit](pool)
    factor = np.where(favored, 2.0 if unit == "flu_season" else UNIT_WEIGHT, 1.0)
    return pool.pool_weight.to_numpy() * factor


def expected_rate(pool, unit):
    w = unit_weights(pool, unit)
    return float((w * pool.septic.to_numpy()).sum() / w.sum())


def sample_unit(pool, unit, n, seed):
    """n patients of a simulated unit, drawn from the pool by unit_weights; returns their pool indices. Distinct
    patients from a natural pool (all of B); with replacement from a reweighted one, whose few heavy controls a
    draw without replacement would run through, raising the septic rate."""
    w = unit_weights(pool, unit)
    natural = bool((pool.pool_weight == 1).all())
    return np.random.default_rng(seed).choice(len(pool), size=n, replace=not natural, p=w / w.sum())


def per_patient(hours, pred, pool):
    """Per-patient sums the unit metrics add up: utility of the predictions, of holding and of the best predictor,
    alarm hours, hours, and detection (first alarm in onset - 12 h .. onset + 3 h); rows in pool order."""
    u_alarm, u_hold, _ = utility_rows(hours.SepsisLabel.to_numpy(), hours.pid.to_numpy())
    h = pd.DataFrame(
        {
            "pid": hours.pid,
            "obs": np.where(pred, u_alarm, u_hold),
            "hold": u_hold,
            "best": np.where(_best_mask(hours), u_alarm, u_hold),
            "alarm_h": pred.astype(int),
            "hours": 1,
            "first": np.where(pred, hours.cut, np.nan),
        }
    )
    g = h.groupby("pid").agg(
        obs=("obs", "sum"), hold=("hold", "sum"), best=("best", "sum"),
        alarm_h=("alarm_h", "sum"), hours=("hours", "sum"), first=("first", "min"),
    ).reindex(pool.pid)  # fmt: skip
    lead = hours.groupby("pid").onset.first().reindex(pool.pid) - g["first"]
    g["detected"] = (pool.septic.to_numpy() == 1) & lead.between(-LATE_H, EARLY_H).to_numpy()
    return g.reset_index(drop=True)


def unit_metrics(stats, septic, idx):
    s, sep = stats.iloc[idx], septic[idx]
    non = s[sep == 0]
    return {
        "septic_rate": float(sep.mean()),
        "utility": float((s.obs - s.hold).sum() / (s.best - s.hold).sum()),
        "sensitivity": float(s.detected.sum() / max(1, sep.sum())),
        "false_alarms_per_patient_day": float(non.alarm_h.sum() / non.hours.sum() * 24),
        "alerts_per_nurse_per_shift": float(s.alarm_h.sum() / s.hours.sum() * SHIFT_H * NURSE_PATIENTS),
    }


def summarize(draws):
    frame = pd.DataFrame(draws)
    return {
        k: {"mean": round(float(v.mean()), 4), "p5": round(float(v.quantile(0.05)), 4),
            "p95": round(float(v.quantile(0.95)), 4)}
        for k, v in frame.items()
    }  # fmt: skip


def score_units(hours, systems, n, seeds):
    """{unit: {"expected_septic_rate", system: summarized metrics}} over the same draws for every system."""
    pool = patients(hours.pid.unique())
    septic = pool.septic.to_numpy()
    stats = {name: per_patient(hours, pred, pool) for name, (_, pred, _) in systems.items()}
    report = {}
    for unit in UNITS:
        draws = [sample_unit(pool, unit, n, seed) for seed in range(seeds)]
        per = {name: [unit_metrics(s, septic, idx) for idx in draws] for name, s in stats.items()}
        base = [m["utility"] for m in per["xgb_alone"]]
        report[unit] = {"expected_septic_rate": round(expected_rate(pool, unit), 4)}
        for name, ms in per.items():
            diff = [m["utility"] - b for m, b in zip(ms, base, strict=True)]
            report[unit][name] = summarize(
                [m | {"utility_minus_xgb": d, "beats_xgb": float(d > 0)} for m, d in zip(ms, diff, strict=True)])  # fmt: skip
    return report, pool


def score(args):
    hours = pd.read_csv(Path(args.out) / args.hours)
    systems = predictions(hours, args.runs)
    report, pool = score_units(hours, systems, args.n, args.seeds)
    # the distinct patients of one typical-B draw through the official scorer, to pin the fast utility to it
    idx = np.unique(sample_unit(pool, "typical_B", args.n, 0))
    sub = hours.pid.isin(pool.pid.iloc[idx]).to_numpy()
    prob, pred, _ = systems["xgb_alone"]
    fast = unit_metrics(per_patient(hours, pred, pool), pool.septic.to_numpy(), idx)["utility"]
    check = official(hours[sub].reset_index(drop=True), prob[sub], pred[sub])["utility"]
    out = {"patients_per_draw": args.n, "draws": args.seeds, "unit_weight": UNIT_WEIGHT,
           "nurse_patients": NURSE_PATIENTS, "shift_h": SHIFT_H,
           "official_check_typical_B_seed0_xgb": {"official": check, "fast": round(fast, 4)}, "units": report}  # fmt: skip
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["official_check_typical_B_seed0_xgb"]))


def stage_rate(args):
    out = Path(args.out)
    hours = pd.read_csv(out / "hours.csv")
    septic = hours.groupby("pid").septic.first()
    pick = []
    for flag, k in ((1, args.septic), (0, args.controls)):
        pids = sorted(septic[septic == flag].index)
        random.Random(args.seed).shuffle(pids)
        pick += pids[:k]
    pick = set(pick)
    hours[hours.pid.isin(pick)].to_csv(out / "rate-hours.csv", index=False)
    n = 0
    with open(out / "rate-prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for line in (out / "llm-prompts.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["case_id"].split("@")[0] not in pick:
                continue
            for x in args.rates:
                chat = [dict(m) for m in r["prompt"]]
                chat[1]["content"] = chat[1]["content"].replace(
                    "\n\n<chart>", f"\n\n{RATE_LINE.format(x=x)}\n\n<chart>", 1)  # fmt: skip
                f.write(json.dumps({"case_id": f"{r['case_id']}#r{x}", "prompt": chat}) + "\n")
                n += 1
    print(json.dumps({"patients": len(pick), "prompts": n, "rates": args.rates}))


def split_rate(args):
    src = Path(args.replies)
    files = {}
    for line in src.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        case, x = r["case_id"].rsplit("#r", 1)
        files.setdefault(x, []).append(json.dumps(r | {"case_id": case}))
    for x, rows in files.items():
        src.with_name(f"{src.stem}-r{x}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(json.dumps({x: len(rows) for x, rows in files.items()}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--out", required=True)
    sc.add_argument("--results", required=True)
    sc.add_argument("--hours", default="hours.csv", help="rate-hours.csv for the rate-line subset")
    sc.add_argument("--n", type=int, default=500, help="patients per simulated unit draw")
    sc.add_argument("--seeds", type=int, default=200)
    sc.add_argument("runs", nargs="*")
    st = sub.add_parser("stage-rate")
    st.add_argument("--out", required=True)
    st.add_argument("--rates", type=int, nargs="+", required=True)
    st.add_argument("--septic", type=int, default=200)
    st.add_argument("--controls", type=int, default=400)
    st.add_argument("--seed", type=int, default=0)
    sp = sub.add_parser("split-rate")
    sp.add_argument("--replies", required=True)
    args = ap.parse_args()
    {"score": score, "stage-rate": stage_rate, "split-rate": split_rate}[args.cmd](args)


if __name__ == "__main__":
    main()
