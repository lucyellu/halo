"""Trainability-test data from the PhysioNet/CinC 2019 challenge (open, CC BY 4.0): hospital A split by patient
into A-train and A-test, hospital B held out whole.

One chart per patient: the 24 hours up to a cut hour T, in the text form of dev73. A septic patient's cut is drawn
0-12 h before Sepsis-3 onset (onset = first SepsisLabel hour + 6, the challenge's convention); a non-septic patient's
cut is drawn from the septic cuts' distribution, so the hour in the header says nothing about the label.

Outputs (in --out):
  sft-train.jsonl        A-train, 50% septic: {messages: [system, user, assistant]} for Halo SFT
  eval-A.jsonl/eval-B.jsonl   {case_id, set, mix: [natural|balanced], label, hbo, chart, prompt}: 300 charts at
                         the hospital's natural septic share, plus septic charts to make a 150/150 balanced set whose
                         non-septic half is the first 150 natural non-septic charts; B adds a natural-large set
                         (default 2,000 charts) that contains the natural 300
  tabular-*.csv          one row per chart for the Kaggle baselines (features from the same 24 h window)

  python competition/sepsis/stage_2019.py --out data/d-trainability
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SYSTEM = """You are the ICU physician covering this patient right now, at the last hour shown. You see only the
chart below: bedside vital signs and lab results, timed in hours since ICU admission. There are no notes, medication
lists or culture results."""
TASK = """Decide whether to raise a sepsis alarm for this patient now. Alarm if sepsis has started in the last few
hours or is likely to start within the next 12 hours; otherwise hold.

Answer with one JSON object only, no other text: {"decision": "alarm" or "hold", "reason": one or two sentences
citing the chart values behind the decision}."""
VITALS = [  # column, label, low, high
    ("HR", "HR", 60, 100),
    ("O2Sat", "SpO2", 92, 100),
    ("Temp", "Temp C", 36, 38),
    ("SBP", "SBP", 90, 160),
    ("MAP", "MAP", 65, 110),
    ("DBP", "DBP", 50, 90),
    ("Resp", "RR", 10, 20),
    ("FiO2", "FiO2", None, None),
]
LABS = [  # column, label, unit, low, high
    ("BaseExcess", "Base excess", "mmol/L", -3, 3),
    ("HCO3", "Bicarbonate", "mmol/L", 22, 29),
    ("pH", "pH", "", 7.35, 7.45),
    ("PaCO2", "pCO2", "mmHg", 35, 45),
    ("SaO2", "SaO2", "%", 94, 100),
    ("AST", "AST", "U/L", 0, 40),
    ("BUN", "Urea nitrogen", "mg/dL", 7, 20),
    ("Alkalinephos", "Alkaline phosphatase", "U/L", 40, 130),
    ("Calcium", "Calcium", "mg/dL", 8.5, 10.5),
    ("Chloride", "Chloride", "mmol/L", 96, 108),
    ("Creatinine", "Creatinine", "mg/dL", 0.5, 1.2),
    ("Bilirubin_direct", "Bilirubin, direct", "mg/dL", 0, 0.3),
    ("Glucose", "Glucose", "mg/dL", 70, 140),
    ("Lactate", "Lactate", "mmol/L", 0.5, 2.0),
    ("Magnesium", "Magnesium", "mg/dL", 1.6, 2.6),
    ("Phosphate", "Phosphate", "mg/dL", 2.5, 4.5),
    ("Potassium", "Potassium", "mmol/L", 3.5, 5.1),
    ("Bilirubin_total", "Bilirubin, total", "mg/dL", 0.1, 1.2),
    ("TroponinI", "Troponin I", "ng/mL", 0, 0.04),
    ("Hct", "Hematocrit", "%", 36, 50),
    ("Hgb", "Hemoglobin", "g/dL", 12, 17),
    ("PTT", "PTT", "s", 25, 36),
    ("WBC", "White blood cells", "K/uL", 4, 12),
    ("Fibrinogen", "Fibrinogen", "mg/dL", 200, 400),
    ("Platelets", "Platelet count", "K/uL", 150, 400),
]
MEASURED = [c for c, *_ in VITALS] + [c for c, *_ in LABS]
WINDOW_H, MIN_CUT_H, MAX_HBO = 24, 6, 12


def fmt(x):
    return f"{x:.2f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def render(stay, cut, age, sex):
    """The chart text for hours (cut - 24, cut] of one stay (rows indexed by ICULOS)."""
    window = stay[(stay.ICULOS > cut - WINDOW_H) & (stay.ICULOS <= cut)]
    lines = []
    for _, row in window.iterrows():
        hour = int(row.ICULOS)
        if (cut - hour) % 2 == 0:  # vitals every 2 h, ending at the cut, as in dev73
            for col, name, _, _ in VITALS:
                if not pd.isna(row[col]):
                    lines.append(f"+{hour:03d}:00  VITAL {name} {fmt(float(row[col]))}")
        for col, name, unit, low, high in LABS:
            if not pd.isna(row[col]):
                flag = " (abnormal)" if not low <= row[col] <= high else ""
                lines.append(f"+{hour:03d}:00  LAB   {name} {fmt(float(row[col]))}{' ' + unit if unit else ''}{flag}")
    band = f"{int(age // 10) * 10}s" if age < 90 else "90+"
    head = (
        f"Patient: {'M' if sex else 'F'}, age band {band}\nAdmission: ICU\nChart shown: the {min(cut, WINDOW_H)} hours "
        f"up to hour {cut} of the ICU stay (times are hours since ICU admission)"
    )
    return head + "\n\n" + "\n".join(lines)


def latest(stay, cut):
    window = stay[(stay.ICULOS > cut - WINDOW_H) & (stay.ICULOS <= cut)]
    return {c: window[c].dropna().iloc[-1] for c in MEASURED if window[c].notna().any()}


def target(label, last):
    """The SFT answer: the decision plus a reason that cites the latest values most relevant to it."""
    named = {"HR": "HR", "Temp": "temp", "Resp": "RR", "MAP": "MAP", "WBC": "WBC", "Lactate": "lactate",
             "Creatinine": "creatinine", "Platelets": "platelets"}  # fmt: skip
    ranges = {c: (lo, hi) for c, _, lo, hi in VITALS} | {c: (lo, hi) for c, _, _, lo, hi in LABS}
    abnormal = [c for c in named if c in last and not ranges[c][0] <= last[c] <= ranges[c][1]]
    shown = abnormal if label else [c for c in named if c in last][:4]
    cited = ", ".join(f"{named[c]} {fmt(float(last[c]))}" for c in shown[:5]) or "few recent values"
    if label:
        reason = f"Latest {cited}: this pattern fits sepsis starting now or within hours, so alarm and start a workup."
        if not abnormal:
            reason = (
                "Values are close to normal, but the trend over the last hours fits early sepsis; alarm and work up."
            )
    elif abnormal:
        reason = f"Latest {cited}, but without a picture of infection that needs action now; hold and keep watching."
    else:
        reason = f"Latest {cited} are within normal ranges; no sign of sepsis, hold."
    return json.dumps({"decision": "alarm" if label else "hold", "reason": reason})


def features(stay, cut):
    """Tabular features for the Kaggle baselines: values (last, min, max, mean over 24 h) and measurement counts."""
    out = {}
    for h in (6, 12, 24):
        w = stay[(stay.ICULOS > cut - h) & (stay.ICULOS <= cut)]
        for c in MEASURED:
            out[f"n{h}_{c}"] = int(w[c].notna().sum())
    w = stay[(stay.ICULOS > cut - WINDOW_H) & (stay.ICULOS <= cut)]
    for c in MEASURED:
        s = w[c].dropna()
        out[f"last_{c}"], out[f"min_{c}"], out[f"max_{c}"], out[f"mean_{c}"] = (
            (s.iloc[-1], s.min(), s.max(), s.mean()) if len(s) else (np.nan,) * 4
        )
    return out


def cases(frame, patients, rng):
    """One chart per patient: (pid, cut, label, hbo). Patients whose onset leaves no cut >= 6 h are skipped."""
    septic, controls = [], []
    for p in patients.itertuples():
        if p.septic:
            onset = int(p.first_label_hour) + 6
            hbos = [h for h in range(MAX_HBO + 1) if MIN_CUT_H <= onset - h <= p.hours]
            if hbos:
                hbo = rng.choice(hbos)
                septic.append((p.pid, onset - hbo, 1, hbo))
        else:
            controls.append(p)
    cuts = [c for _, c, _, _ in septic]
    picked = []
    for p in controls:
        options = [c for c in cuts if c <= p.hours]
        if options:
            picked.append((p.pid, rng.choice(options), 0, None))
    return septic, picked


def build(args):
    rng = random.Random(args.seed)
    patients = pd.read_csv(HERE / "data" / "ch2019-patients.csv")
    frames = {s: pd.read_parquet(HERE / "data" / f"ch2019-set{s}.parquet") for s in "AB"}
    a = patients[patients.set == "A"].pid.tolist()
    rng.shuffle(a)
    test_a = set(a[: round(len(a) * args.test_share)])
    splits = {
        "A-train": patients[(patients.set == "A") & ~patients.pid.isin(test_a)],
        "A-test": patients[patients.pid.isin(test_a)],
        "B": patients[patients.set == "B"],
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, pts in splits.items():
        frame = frames["B" if name == "B" else "A"]
        stays = {pid: g for pid, g in frame[frame.pid.isin(set(pts.pid))].groupby("pid")}
        septic, controls = cases(frame, pts, rng)
        if name == "A-train":
            rng.shuffle(controls)
            chosen = septic + controls[: len(septic)]
            rng.shuffle(chosen)
            tag = {}
        else:
            share = pts.septic.mean()
            rng.shuffle(septic)
            rng.shuffle(controls)
            n_pos = round(args.n_eval * share)
            natural = septic[:n_pos] + controls[: args.n_eval - n_pos]
            balanced = septic[: args.n_eval // 2] + controls[: args.n_eval // 2]
            # a larger natural set on B (task F); its first charts are the natural 300, so the D sets are unchanged
            n_large = args.n_natural_large if name == "B" else 0
            n_pos_large = round(n_large * share)
            large = septic[:n_pos_large] + controls[: n_large - n_pos_large]
            tag = {c[0]: [] for c in natural + balanced + large}
            for mix, group in (("natural", natural), ("balanced", balanced), ("natural-large", large)):
                for c in group:
                    tag[c[0]].append(mix)
            chosen = list({c[0]: c for c in natural + balanced + large}.values())
        rows, table = [], []
        for pid, cut, label, hbo in chosen:
            stay = stays[pid]
            age, sex = float(stay.Age.iloc[0]), int(stay.Gender.iloc[0])
            chart = render(stay, cut, age, sex)
            prompt = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{TASK}\n\n<chart>\n{chart}\n</chart>"},
            ]
            if name == "A-train":
                rows.append(
                    {"messages": prompt + [{"role": "assistant", "content": target(label, latest(stay, cut))}]}
                )
            else:
                rows.append({"case_id": f"{pid}@h{cut}", "set": name, "mix": tag[pid], "label": label, "hbo": hbo,
                             "chart": chart, "prompt": prompt})  # fmt: skip
            table.append({"pid": pid, "cut": cut, "label": label, "hbo": hbo, "age": age, "sex": sex,
                          "mix": "|".join(tag.get(pid, [])), **features(stay, cut)})  # fmt: skip
        fname = "sft-train.jsonl" if name == "A-train" else f"eval-{name[0]}.jsonl"
        with open(out / fname, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        pd.DataFrame(table).to_csv(out / f"tabular-{name}.csv", index=False)
        # the tabular baselines train on every A-train chart, not only the balanced SFT subset
        if name == "A-train":
            every = []
            for pid, cut, label, hbo in septic + controls:
                stay = stays[pid]
                every.append({"pid": pid, "cut": cut, "label": label, "hbo": hbo, "age": float(stay.Age.iloc[0]),
                              "sex": int(stay.Gender.iloc[0]), "mix": "", **features(stay, cut)})  # fmt: skip
            pd.DataFrame(every).to_csv(out / "tabular-A-train-all.csv", index=False)
        stats[name] = {"patients": len(pts), "septic_patients": int(pts.septic.sum()), "charts": len(rows),
                       "septic_charts": sum(c[2] for c in chosen)}  # fmt: skip
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--test-share", type=float, default=0.2)
    parser.add_argument("--n-eval", type=int, default=300)
    parser.add_argument("--n-natural-large", type=int, default=2000, help="natural-mix charts on B (0: none)")
    parser.add_argument("--seed", type=int, default=0)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
