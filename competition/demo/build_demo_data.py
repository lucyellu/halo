"""Build the static data bundle for the interactive demo (demo, results dashboard, run comparison, dataset explorer).

Everything here is PhysioNet 2019 (CC BY 4.0) or our own model outputs on it: no MIMIC data. The cohort, screener
scores, alarm hours and prompts come from judge_eval.py's own functions, so they match the saved replies exactly.

Inputs that live on the Modal volume `halo-runs` (fetch with `modal volume get`):
  --replies   judge-test/<tag>-s<seed>/replies.jsonl for base, grpo-wc-live-r1, grpo-wc3-live-r1 and seeds 0-2,
              saved as <dir>/<tag>-s<seed>.jsonl
  --train     port-veto/gpt-oss-20b/grpo-wc3-live-r1/{groups.jsonl,wc-details.jsonl,wc-stats.json,train.log}

  python competition/demo/build_demo_data.py --replies <dir> --train <dir> --out <app>/public/data
"""

import argparse
import ast
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMP = HERE.parent
SEPSIS = COMP / "sepsis"
RESULTS = COMP / "results"
sys.path.insert(0, str(SEPSIS))

import judge_eval as je  # noqa: E402

MODELS = {  # key in the app -> (judge-test tag, label)
    "base": ("base", "Base gpt-oss-20b"),
    "wc": ("grpo-wc-live-r1", "GRPO, 2 White Circle policies"),
    "wc3": ("grpo-wc3-live-r1", "GRPO, 3 White Circle policies (submitted)"),
}
SEEDS = (0, 1, 2)
CHART_VARS = [c for c, _ in je.VITALS_CHART] + [c for c, *_ in je.LABS_CHART]
TAU = 0.5


def num(x, nd=2):
    """Round like judge_eval.fmt so the browser's toFixed(2) reproduces the prompt text exactly."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return float(je.fmt(float(x))) if nd == 2 else round(float(x), nd)


def write(path: Path, obj) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, separators=(",", ":"), allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return len(text)


def load_replies(replies_dir: Path, tag: str, seed: int) -> dict:
    out = {}
    with (replies_dir / f"{tag}-s{seed}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["case_id"]] = r
    return out


def reason_of(reply: str) -> str:
    try:
        return str(json.loads(reply).get("reason", ""))
    except (json.JSONDecodeError, AttributeError):
        return reply


def cohort(seed: int):
    """judge_eval.main up to the prompts, without the LLM."""
    picked, frame = je.sample_unit_B("typical_B", 3000, seed)
    meta = json.loads((SEPSIS / "models" / "signature-clean" / "meta.json").read_text(encoding="utf-8"))
    starts, ends = je.patient_groups(frame["pid"])
    sizes = ends - starts
    row = np.arange(len(frame)) - np.repeat(starts, sizes)
    features = je.signature_columns(frame, row)
    medians = meta.get("medians") or {}
    x = np.column_stack([features[name] for name in meta["features"]])
    x = np.where(np.isnan(x), [medians.get(name, np.nan) for name in meta["features"]], x)
    gain = je.lgbm_predict(SEPSIS / "models" / "signature-clean" / "model.txt", x)
    prob = 1.0 / (1.0 + np.exp(-(gain - meta["threshold"]) / meta["scale"]))
    alarm = gain >= meta["threshold"]
    labels = frame["SepsisLabel"]
    first = np.minimum.reduceat(np.where(labels == 1, row, np.inf), starts)
    t_sepsis = np.repeat(first - je.DT_OPTIMAL, sizes)
    keep = row <= t_sepsis + je.DT_LATE
    hours = np.rec.fromarrays(
        [frame["pid"][keep], frame["ICULOS"][keep], labels[keep],
         np.repeat(np.isfinite(first), sizes)[keep], np.repeat(picked["first_label_hour"] + 6, sizes)[keep]],
        names=["pid", "cut", "SepsisLabel", "septic", "onset"],
    )  # fmt: skip
    sirs = je.sirs_flags_hourly(frame)[keep]
    return frame[keep], hours, prob[keep], alarm[keep], sirs


def kept_mask(hours, alarm, replies) -> np.ndarray:
    rows = np.flatnonzero(alarm)
    veto = np.zeros(len(hours), bool)
    veto[rows] = [(replies[f"{hours.pid[i]}@h{hours.cut[i]}"]["p_veto"] or 0.0) >= TAU for i in rows]
    return alarm & ~veto


def patient_outcome(septic: bool, onset: float, cuts: np.ndarray, pred: np.ndarray) -> dict:
    n = int(pred.sum())
    first = int(cuts[pred][0]) if n else None
    if not septic:
        return {"alerts": n, "first": first, "outcome": "silent" if n == 0 else "false_alarm"}
    if first is None:
        return {"alerts": n, "first": None, "lead": None, "outcome": "missed"}
    lead = float(onset - first)
    if lead > -je.DT_EARLY:
        outcome = "too_early"
    elif lead >= -je.DT_LATE:
        outcome = "in_window"
    else:
        outcome = "late"
    return {"alerts": n, "first": first, "lead": lead, "outcome": outcome}


def build_runs(replies_dir: Path, out: Path) -> dict:
    runs = {"tau": TAU, "models": {k: v[1] for k, v in MODELS.items()}, "seeds": {}}
    for seed in SEEDS:
        frame, hours, prob, alarm, sirs = cohort(seed)
        reps = {k: load_replies(replies_dir, tag, seed) for k, (tag, _) in MODELS.items()}
        preds = {"screener": alarm} | {k: kept_mask(hours, alarm, r) for k, r in reps.items()}

        # Check against the saved judge-eval summaries before trusting anything downstream.
        check = {}
        for k, (tag, _) in MODELS.items():
            saved = json.loads((RESULTS / "judge-eval" / f"{tag}-s{seed}.json").read_text(encoding="utf-8"))
            mine = je.clinical_metrics(hours, preds[k], sirs)
            for key in ("false_alarms_per_patient_day", "sensitivity", "kept_alarm_hours"):
                if mine[key] != saved["veto_pipeline"][key]:
                    raise SystemExit(f"seed {seed} {k}: {key} {mine[key]} != saved {saved['veto_pipeline'][key]}")
            check[k] = "matches saved summary"

        starts, ends = je.patient_groups(hours.pid)
        table = []
        for s, e in zip(starts, ends, strict=True):
            septic = bool(hours.septic[s])
            onset = float(hours.onset[s]) if septic else None
            st = frame[s:e]
            rec = {
                "pid": str(hours.pid[s]),
                "age": num(st["Age"][0], 0),
                "sex": "M" if int(st["Gender"][0]) else "F",
                "unit": "MICU" if st["Unit1"][0] == 1 else ("SICU" if st["Unit2"][0] == 1 else None),
                "hours": int(e - s),
                "septic": septic,
                "onset": onset,
                "sirs": bool(sirs[s:e].any()) and not septic,
                "maxScore": round(float(prob[s:e].max()), 3),
            }
            for k, p in preds.items():
                rec[k] = patient_outcome(septic, onset, hours.cut[s:e], p[s:e])
            table.append(rec)

        summaries = {}
        for k, (tag, _) in MODELS.items():
            saved = json.loads((RESULTS / "judge-eval" / f"{tag}-s{seed}.json").read_text(encoding="utf-8"))
            summaries[k] = saved["veto_pipeline"]
            summaries["screener"] = saved["screener_alone"]
        runs["seeds"][str(seed)] = {"summary": summaries, "check": check, "alarm_hours": int(alarm.sum())}
        write(out / "runs" / f"patients-s{seed}.json", table)

        if seed == 0:
            build_patients(frame, hours, prob, alarm, sirs, reps, table, out)
    write(out / "runs.json", runs)
    return runs


def build_patients(frame, hours, prob, alarm, sirs, reps, table, out: Path) -> None:
    """Per-patient detail for a curated seed-0 set: every septic stay plus the stays where the models disagree."""
    by_pid = {r["pid"]: r for r in table}
    septic = [p for p, r in by_pid.items() if r["septic"]]
    non = [r for r in table if not r["septic"] and r["screener"]["alerts"] > 0]
    non.sort(key=lambda r: (-(abs(r["base"]["alerts"] - r["wc3"]["alerts"])), r["pid"]))
    disagree = [r["pid"] for r in non[:140]]
    sirs_extra = [r["pid"] for r in non if r["sirs"] and r["pid"] not in disagree][:40]
    quiet = [r["pid"] for r in table if not r["septic"] and r["screener"]["alerts"] == 0]
    chosen = set(septic + disagree + sirs_extra + random.Random(0).sample(quiet, 20))

    starts, ends = je.patient_groups(hours.pid)
    index, golden = [], []
    prompts = {}
    for s, e in zip(starts, ends, strict=True):
        pid = str(hours.pid[s])
        if pid not in chosen:
            continue
        st = frame[s:e]
        decisions = {}
        for i in np.flatnonzero(alarm[s:e]):
            cut = int(hours.cut[s + i])
            cid = f"{pid}@h{cut}"
            d = {"s": f"{float(prob[s + i]):.2f}"}
            for k, r in reps.items():
                rep = r[cid]
                d[k] = {"keep": int((rep["p_veto"] or 0.0) < TAU), "p": round(float(rep["p_veto"] or 0.0), 3),
                        "r": reason_of(rep["reply"])}  # fmt: skip
            decisions[str(cut)] = d
        detail = {
            "pid": pid,
            "age": num(st["Age"][0], 1),
            "sex": "M" if int(st["Gender"][0]) else "F",
            "unit": by_pid[pid]["unit"],
            "septic": by_pid[pid]["septic"],
            "onset": by_pid[pid]["onset"],
            "hour": [int(h) for h in st["ICULOS"]],
            "label": [int(v) for v in st["SepsisLabel"]],
            "score": [round(float(v), 4) for v in prob[s:e]],
            "alarm": [int(v) for v in alarm[s:e]],
            "sirs": [int(v) for v in sirs[s:e]],
            "vars": {c: [num(v) for v in st[c]] for c in CHART_VARS},
            "decisions": decisions,
            "outcomes": {k: by_pid[pid][k] for k in ("screener", *MODELS)},
        }
        write(out / "patients" / f"{pid}.json", detail)
        index.append({k: by_pid[pid][k] for k in ("pid", "age", "sex", "unit", "hours", "septic", "onset", "sirs")}
                     | {"alarms": by_pid[pid]["screener"]["alerts"],
                        "base": by_pid[pid]["base"]["alerts"], "wc3": by_pid[pid]["wc3"]["alerts"],
                        "outcome": by_pid[pid]["wc3"]["outcome"]})  # fmt: skip
        if decisions:
            prompts[pid] = (frame[s:e], alarm[s:e], prob[s:e])

    # Golden prompts: the exact text judge_eval sends, for the app's TypeScript renderer to be checked against.
    for pid in sorted(prompts)[:12]:
        st, al, pr = prompts[pid]
        for r in je.render_stay_prompts(st, al, pr)[:3]:
            text = je.render_prompt_text(r["prompt"], HERE.parents[1] / "jinja-templates" / "gpt-oss" / "gpt-oss-multiturn.jinja") + je.PREFIX
            golden.append({"case_id": r["case_id"], "messages": r["prompt"], "text": text})
    write(out / "patients" / "index.json", sorted(index, key=lambda r: r["pid"]))
    write(out / "golden-prompts.json", golden)


def build_results(out: Path, train: Path) -> None:
    def jl(p):
        return json.loads((RESULTS / p).read_text(encoding="utf-8"))

    judge = {k: {str(s): jl(f"judge-eval/{tag}-s{s}.json") for s in SEEDS} for k, (tag, _) in MODELS.items()}

    def mean(k, field, part="veto_pipeline"):
        vals = [judge[k][str(s)][part][field] for s in SEEDS]
        return {"mean": round(float(np.mean(vals)), 4), "seeds": vals}

    fields = ["official_utility", "false_alarms_per_patient_day", "alerts_per_nurse_per_shift", "sensitivity",
              "any_alarm_by_onset+3", "early_alarm_share", "sirs_lookalike_fa_per_patient_day", "auroc",
              "non_septic_ever_alarmed", "vetoes", "veto_precision", "parse_rate", "reason_has_number_rate"]  # fmt: skip
    headline = {"screener": {f: mean("base", f, "screener_alone") for f in fields[:9]}}
    headline |= {k: {f: mean(k, f) for f in fields} for k in MODELS}

    score_wc3 = jl("port-veto/score-wc3-live.json")
    general = {k: jl(f"general/{tag}/summary.json") for k, (tag, _) in MODELS.items()}
    audits = {"two_policy": jl("port-veto/wc-audit-hospital-b.json"), "three_policy": jl("port-veto/wc3-audit-hospital-b.json")}

    curve = []
    log = train / "train.log"
    if log.exists():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("{'loss'"):
                d = ast.literal_eval(line)
                curve.append({k: float(d[k]) for k in ("loss", "grad_norm", "learning_rate", "negative/kl_mean")
                              if k in d} | ({"epoch": float(d["epoch"])} if "epoch" in d else {}))  # fmt: skip
    wc_stats = json.loads((train / "wc-stats.json").read_text(encoding="utf-8")) if (train / "wc-stats.json").exists() else None

    results = {
        "models": {k: v[1] for k, v in MODELS.items()} | {"screener": "Screener alone (signature LightGBM)"},
        "eval": {"patients_per_seed": 3000, "seeds": list(SEEDS), "hospital": "PhysioNet 2019 Hospital B (held out)",
                 "septic_rate": 0.057, "tau": TAU},  # fmt: skip
        "headline": headline,
        "judge": judge,
        "units": score_wc3.get("units"),
        "m_sample": score_wc3.get("full_B_sample"),
        "general": general,
        "audits": audits,
        "training": {"data": jl("port-veto/data-stats.json"), "grpo_curve": curve, "wc_round": wc_stats},
    }
    write(out / "results.json", results)


def build_dataset(out: Path, train: Path) -> None:
    import pandas as pd  # noqa: PLC0415

    sets = {}
    a = pd.read_parquet(SEPSIS / "data" / "ch2019-setA.parquet")
    with np.load(SEPSIS / "data" / "ch2019-setB.npz", allow_pickle=False) as z:
        b = pd.DataFrame({k: z[k] for k in z.files})
    for name, df in (("A", a), ("B", b)):
        g = df.groupby("pid", sort=False)
        per = g.agg(hours=("ICULOS", "size"), septic=("SepsisLabel", "max"), age=("Age", "first"),
                    sex=("Gender", "first"), u1=("Unit1", "first"), u2=("Unit2", "first"))  # fmt: skip
        sep_pids = set(per.index[per.septic == 1])
        is_sep = df["pid"].isin(sep_pids)
        variables = {}
        for c in CHART_VARS + ["EtCO2", "Calcium"]:
            col = df[c]
            obs = col.notna()
            ss, ns = col[is_sep].dropna(), col[~is_sep].dropna()
            sample = col.dropna()
            sample = sample.sample(min(4000, len(sample)), random_state=0) if len(sample) else sample
            variables[c] = {
                "observed": round(float(obs.mean()), 4),
                "patients_ever": round(float(df.loc[obs, "pid"].nunique() / len(per)), 4),
                "q": [num(v) for v in np.nanpercentile(sample, [1, 5, 25, 50, 75, 95, 99])] if len(sample) else None,
                "median_septic": num(ss.median()) if len(ss) else None,
                "median_non": num(ns.median()) if len(ns) else None,
                "hist": hist(sample) if len(sample) else None,
            }
        sets[name] = {
            "patients": int(len(per)),
            "hours": int(len(df)),
            "septic_patients": int(per.septic.sum()),
            "septic_rate": round(float(per.septic.mean()), 4),
            "los": [int(v) for v in np.percentile(per.hours, [5, 25, 50, 75, 95])],
            "los_hist": hist(np.clip(per.hours.to_numpy(), 0, 336), bins=28, lo=0, hi=336),
            "age_bands": {f"{lo}s" if lo < 90 else "90+": int(((per.age >= lo) & (per.age < lo + 10 if lo < 90 else per.age < 200)).sum())
                          for lo in range(10, 100, 10)},  # fmt: skip
            "sex": {"F": int((per.sex == 0).sum()), "M": int((per.sex == 1).sum())},
            "unit": {"MICU": int((per.u1 == 1).sum()), "SICU": int((per.u2 == 1).sum()),
                     "unknown": int((per.u1.isna() & per.u2.isna()).sum())},  # fmt: skip
            "variables": variables,
        }

    groups = []
    gp, dp = train / "groups.jsonl", train / "wc-details.jsonl"
    if gp.exists() and dp.exists():
        rows = [json.loads(line) for line in gp.open(encoding="utf-8")]
        details = [json.loads(line) for line in dp.open(encoding="utf-8")]
        # groups.jsonl keeps the scored groups in order and drops the ones with no reward spread.
        matched, j = [], 0
        for r in rows:
            while details[j]["rewards"] != r["rewards"]:
                j += 1
            matched.append(details[j])
            j += 1
        for i in sorted(random.Random(0).sample(range(len(rows)), min(40, len(rows)))):
            r, d = rows[i], matched[i]
            user = r["prompt"][-1]["content"]
            groups.append({
                "case_id": d["case_id"],
                "true_alarm": d["true_alarm"],
                "score": user.split("risk score ", 1)[-1][:4],
                "chart": user.split("<chart>\n", 1)[-1].rsplit("\n</chart>", 1)[0],
                "completions": r["completions"],
                "rewards": r["rewards"],
                "outcome_rewards": d["v6_rewards"],
                "wc": d["wc"],
            })
    stats = json.loads((RESULTS / "port-veto" / "data-stats.json").read_text(encoding="utf-8"))
    write(out / "dataset.json", {"sets": sets, "training": {"sft": stats, "grpo_groups": groups,
                                                             "policies": json.loads((SEPSIS / "whitecircle_policies.json").read_text(encoding="utf-8"))}})  # fmt: skip


def hist(values, bins=30, lo=None, hi=None):
    values = np.asarray(values, float)
    lo = float(np.nanpercentile(values, 1)) if lo is None else lo
    hi = float(np.nanpercentile(values, 99)) if hi is None else hi
    if hi <= lo:
        hi = lo + 1
    counts, edges = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))
    return {"edges": [round(float(e), 3) for e in edges], "counts": [int(c) for c in counts]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replies", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=("results", "runs", "dataset"))
    args = ap.parse_args()
    if args.only in (None, "results"):
        build_results(args.out, args.train)
        print("results.json")
    if args.only in (None, "dataset"):
        build_dataset(args.out, args.train)
        print("dataset.json")
    if args.only in (None, "runs"):
        runs = build_runs(args.replies, args.out)
        print(json.dumps({s: v["check"] for s, v in runs["seeds"].items()}))


if __name__ == "__main__":
    main()
