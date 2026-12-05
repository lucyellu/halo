"""Tasks L and M: every system scored hour by hour with the official 2019 Challenge utility (evaluate_sepsis_score.py,
vendored unchanged) on one fixed hospital B sample.

L, `train`: XGBoost on every hour of every A-train stay, label = the hour's SepsisLabel (the Challenge's target).
Features are replay.hourly_features (last/min/max/mean over the 24 h window, age, sex) without the ICU hour and
without HospAdmTime. The threshold maximizes official normalized utility on out-of-fold A-train hours.

M, `stage`: the B sample is every septic B patient plus the J replay's 2,000 seeded non-septic ones. A septic stay
is cut at row t_sepsis + 3 (t_sepsis = first SepsisLabel row + 6): the utility of every later row is 0 whatever
the prediction, so the official score is unchanged; AUROC and false alarms are over the rows kept.
`score`: each system's hourly predictions -> one PSV pair per patient -> evaluate_sepsis_score().

  python competition/sepsis/official.py train --out competition/sepsis/models/xgb-hourly
  python competition/sepsis/official.py stage --out data/m-official [--every 2]
  python competition/sepsis/official.py score --out data/m-official --results competition/results/m-official/m.json \
      llm:base=<out.jsonl> llm:d=<out.jsonl> veto:sft=<out.jsonl> veto:grpo=<out.jsonl>
LLM replies (veto_vllm.py) carry case_id "<pid>@h<ICULOS>" and p_veto = p(hold) / (p(hold) + p(alarm)).
"""

import argparse
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from evaluate_sepsis_score import evaluate_sepsis_score
from replay import B_NON_SEPTIC, hourly_features, replay_metrics
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from stage_2019 import HERE, SYSTEM, TASK, render
from veto_data import prompt as veto_prompt
from xgb_values import PARAMS

DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3  # the Challenge's timing, in rows (hours)


def features(frame):
    """Hourly values-only features, without the ICU hour."""
    feats = hourly_features(frame).drop(columns=["cut"])
    return feats.drop(columns=["pid"])


def _best_mask(hours):
    """Rows the Challenge's best predictor alarms on: t_sepsis - 12 .. t_sepsis + 3."""
    first = hours[hours.SepsisLabel == 1].groupby("pid").row.min().reindex(hours.pid).to_numpy()
    t = hours.row.to_numpy() - (first - DT_OPTIMAL)
    return ~np.isnan(first) & (t >= DT_EARLY) & (t <= DT_LATE)


def utility_rows(labels, pids):
    """Per-row utility of an alarm and of a hold under compute_prediction_utility, vectorized for threshold search."""
    df = pd.DataFrame({"pid": pids, "y": labels})
    row = df.groupby("pid", sort=False).cumcount().to_numpy()
    first = df[df.y == 1].groupby("pid").y.idxmin()  # index of first label row
    first_row = pd.Series(row[first.to_numpy()], index=first.index).reindex(df.pid).to_numpy()
    septic = ~np.isnan(first_row)
    t = row - np.where(septic, first_row - DT_OPTIMAL, np.inf)  # t - t_sepsis
    u_alarm = np.where(septic, 0.0, -0.05)
    u_hold = np.zeros(len(df))
    early, late = septic & (t <= DT_OPTIMAL), septic & (t > DT_OPTIMAL) & (t <= DT_LATE)
    u_alarm[early] = np.maximum((t[early] - DT_EARLY) / (DT_OPTIMAL - DT_EARLY), -0.05)
    u_alarm[late] = -(t[late] - DT_LATE) / (DT_LATE - DT_OPTIMAL)
    u_hold[late] = 2 * (t[late] - DT_OPTIMAL) / (DT_OPTIMAL - DT_LATE)
    best = septic & (t >= DT_EARLY) & (t <= DT_LATE)
    return u_alarm, u_hold, float(np.where(best, u_alarm, u_hold).sum())


def normalized(u_alarm, u_hold, best, alarms):
    inaction = u_hold.sum()
    return float((np.where(alarms, u_alarm, u_hold).sum() - inaction) / (best - inaction))


def load_stays(hospital, pids):
    frame = pd.read_parquet(HERE / "data" / f"ch2019-set{hospital}.parquet")
    return frame[frame.pid.isin(pids)].sort_values(["pid", "ICULOS"]).reset_index(drop=True)


def train(args):
    t0 = time.time()
    a_train = sorted(pd.read_csv(Path(args.data) / "tabular-A-train-all.csv").pid)
    frame = load_stays("A", a_train)
    x, y = features(frame), frame.SepsisLabel.to_numpy()
    cols = list(x.columns)
    medians = x.median()
    x = x.fillna(medians)
    oof = np.zeros(len(x))
    pos_weight = float((y == 0).sum() / (y == 1).sum())
    for fold_train, fold_test in GroupKFold(5).split(x, y, groups=frame.pid):
        model = xgb.XGBClassifier(**PARAMS, scale_pos_weight=pos_weight).fit(x.iloc[fold_train], y[fold_train])
        oof[fold_test] = model.predict_proba(x.iloc[fold_test])[:, 1]
    u_alarm, u_hold, best = utility_rows(y, frame.pid.to_numpy())
    grid = np.round(np.arange(0.05, 0.99, 0.01), 2)
    curve = {float(g): normalized(u_alarm, u_hold, best, oof >= g) for g in grid}
    threshold = max(curve, key=curve.get)
    model = xgb.XGBClassifier(**PARAMS, scale_pos_weight=pos_weight).fit(x, y)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(out / "model.json")
    meta = {"features": cols, "medians": {c: float(v) for c, v in medians.items()}, "threshold": threshold,
            "params": PARAMS, "scale_pos_weight": pos_weight, "train_patients": len(a_train), "train_rows": len(x),
            "train_septic_rows": int(y.sum()), "oof_auroc": round(roc_auc_score(y, oof), 4),
            "oof_utility": round(curve[threshold], 4), "oof_alarm_rate": round(float((oof >= threshold).mean()), 4),
            "utility_curve": {k: round(v, 4) for k, v in curve.items()}, "seconds": round(time.time() - t0, 1)}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("features", "medians", "utility_curve")}))


def stage(args):
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    model = xgb.XGBClassifier()
    model.load_model(Path(args.meta).with_name("model.json"))
    patients = pd.read_csv(HERE / "data" / "ch2019-patients.csv")
    b = patients[patients.set == "B"]
    controls = sorted(b[b.septic == 0].pid)
    random.Random(args.seed).shuffle(controls)  # the J replay's controls
    picked = b[b.septic.eq(1) | b.pid.isin(controls[: args.n_controls])]
    frame = load_stays("B", set(picked.pid))
    frame["row"] = frame.groupby("pid").cumcount()
    first = frame[frame.SepsisLabel == 1].groupby("pid").row.min()
    t_sepsis = (first - DT_OPTIMAL).reindex(frame.pid).to_numpy()
    keep = np.isnan(t_sepsis) | (frame.row.to_numpy() <= t_sepsis + DT_LATE)
    feats = features(frame)
    frame["score"] = model.predict_proba(feats[meta["features"]].fillna(pd.Series(meta["medians"])))[:, 1]
    frame = frame[keep].reset_index(drop=True)
    frame["septic"] = frame.groupby("pid").SepsisLabel.transform("max")
    frame["onset"] = frame.pid.map(picked.set_index("pid").first_label_hour + 6)
    frame["cut"] = frame.ICULOS
    frame["alarm"] = frame.score >= meta["threshold"]
    # the LLM alone is asked every --every hours from each stay's first row; the hours between carry its answer
    frame["asked"] = frame.row % args.every == 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["pid", "row", "cut", "SepsisLabel", "septic", "onset", "score", "alarm", "asked"]
    frame[cols].to_csv(out / "hours.csv", index=False)
    stays = dict(iter(frame.groupby("pid")))
    full = dict(iter(load_stays("B", set(picked.pid)).groupby("pid")))
    n_llm = n_veto = 0
    with (
        open(out / "llm-prompts.jsonl", "w", encoding="utf-8", newline="\n") as llm,
        open(out / "veto-prompts.jsonl", "w", encoding="utf-8", newline="\n") as veto,
    ):
        for pid, stay in stays.items():
            raw = full[pid]
            age, sex = float(raw.Age.iloc[0]), int(raw.Gender.iloc[0])
            for r in stay[stay.asked | stay.alarm].itertuples():
                chart = render(raw, int(r.cut), age, sex)
                case = f"{pid}@h{int(r.cut)}"
                if r.asked:
                    user = f"{TASK}\n\n<chart>\n{chart}\n</chart>"
                    chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
                    llm.write(json.dumps({"case_id": case, "prompt": chat}) + "\n")
                    n_llm += 1
                if r.alarm:
                    veto.write(
                        json.dumps({"case_id": case, "prompt": veto_prompt(chart, r.score, meta["threshold"])}) + "\n"
                    )
                    n_veto += 1
    septic = frame.groupby("pid").septic.first()
    stats = {"patients": len(septic), "septic": int(septic.sum()), "rows": len(frame), "alarm_rows": int(frame.alarm.sum()),
             "llm_prompts": n_llm, "veto_prompts": n_veto, "every": args.every, "threshold": meta["threshold"]}  # fmt: skip
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats))


def official(hours, prob, pred):
    """evaluate_sepsis_score() on one PSV pair per patient, exactly as the Challenge ran it."""
    with tempfile.TemporaryDirectory() as tmp:
        labels_dir, preds_dir = Path(tmp) / "labels", Path(tmp) / "preds"
        labels_dir.mkdir()
        preds_dir.mkdir()
        h = hours.assign(p=prob, b=pred.astype(int))
        for pid, g in h.groupby("pid", sort=False):
            (labels_dir / f"{pid}.psv").write_text(
                "SepsisLabel\n" + "\n".join(str(int(v)) for v in g.SepsisLabel) + "\n", encoding="utf-8")  # fmt: skip
            (preds_dir / f"{pid}.psv").write_text(
                "PredictedProbability|PredictedLabel\n"
                + "\n".join(f"{p:.6f}|{b}" for p, b in zip(g.p, g.b, strict=True)) + "\n", encoding="utf-8")  # fmt: skip
        auroc, auprc, accuracy, f_measure, utility = evaluate_sepsis_score(str(labels_dir), str(preds_dir))
    return {"utility": round(float(utility), 4), "auroc": round(float(auroc), 4), "auprc": round(float(auprc), 4),
            "accuracy": round(float(accuracy), 4), "f_measure": round(float(f_measure), 4)}  # fmt: skip


def read_replies(path):
    return {(r := json.loads(x))["case_id"]: r for x in Path(path).read_text(encoding="utf-8").splitlines() if x}


def report_row(hours, prob, pred):
    """The official scores, the utility with the sampled controls reweighted to B's mix, and the J replay metrics."""
    weight = np.where(hours.septic == 1, 1.0, B_NON_SEPTIC / (hours[hours.septic == 0].pid.nunique()))
    u_alarm, u_hold, _ = utility_rows(hours.SepsisLabel.to_numpy(), hours.pid.to_numpy())
    best_rows = np.where(_best_mask(hours), u_alarm, u_hold)
    b_mix = ((np.where(pred, u_alarm, u_hold) - u_hold) * weight).sum() / ((best_rows - u_hold) * weight).sum()
    return official(hours, prob, pred) | {"utility_B_mix": round(float(b_mix), 4)} | replay_metrics(hours, pred)


def predictions(hours, runs):
    """{system: (probability, decision)} per hour for XGBoost alone and each "llm:<name>=<replies>",
    "veto:<name>=<replies>" or "table:<name>=<csv of pid, row, prob, alarm>" run; the veto rows also carry their veto
    count."""
    keys = (hours.pid + "@h" + hours.cut.astype(str)).to_numpy()
    alarm = hours.alarm.to_numpy()
    systems = {"xgb_alone": (hours.score.to_numpy(), alarm, {})}
    for spec in runs:
        kind, rest = spec.split(":", 1)
        name, path = rest.split("=", 1)
        if kind == "table":
            t = hours[["pid", "row"]].merge(pd.read_csv(path), on=["pid", "row"], how="left", validate="1:1")
            if t.prob.isna().any():
                raise ValueError(f"{name}: {int(t.prob.isna().sum())} hours missing from {path}")
            systems[name] = (t.prob.to_numpy(), t.alarm.to_numpy(bool), {})
            continue
        replies = read_replies(path)
        if kind == "llm":
            # P(alarm) at asked hours, carried forward to the hours between; greedy decision = P(alarm) >= 0.5
            p = pd.Series([1 - replies[k]["p_veto"] if a else np.nan for k, a in zip(keys, hours.asked, strict=True)])
            missing = int(hours.asked.sum() - p.notna().sum())
            if missing:
                raise ValueError(f"{name}: {missing} asked hours have no reply or no P(veto)")
            p = p.groupby(hours.pid).ffill().to_numpy()
            systems[f"{name}_alone"] = (p, p >= 0.5, {})
        else:
            missing = [k for k, a in zip(keys, alarm, strict=True) if a and k not in replies]
            if missing:
                raise ValueError(f"{name}: no reply for {len(missing)} alarm hours, e.g. {missing[0]}")
            # the greedy first decision token: veto when P(hold) > P(alarm); no readable token keeps the alarm
            veto = np.array([a and (replies[k]["p_veto"] or 0) > 0.5 for k, a in zip(keys, alarm, strict=True)])
            kept = alarm & ~veto
            # ranked by (kept, XGBoost score): consistent with the binary decision, as the scorer expects
            prob = np.where(kept, 0.5 + hours.score / 2, hours.score / 2)
            systems[f"{name}_veto"] = (prob, kept, {"vetoes": int(veto.sum())})
    return systems


def score(args):
    hours = pd.read_csv(Path(args.out) / "hours.csv")
    report = {
        name: report_row(hours, prob, pred) | extra
        for name, (prob, pred, extra) in predictions(hours, args.runs).items()
    }
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--out", required=True)
    tr.add_argument("--data", default="data/f-fold", help="holds tabular-A-train-all.csv (the A-train patients)")
    st = sub.add_parser("stage")
    st.add_argument("--out", required=True)
    st.add_argument("--meta", default=str(HERE / "models" / "xgb-hourly" / "meta.json"))
    st.add_argument("--n-controls", type=int, default=2000)
    st.add_argument("--seed", type=int, default=0)
    st.add_argument("--every", type=int, default=1, help="ask the LLM alone every N hours, carrying its answer")
    sc = sub.add_parser("score")
    sc.add_argument("--out", required=True)
    sc.add_argument("--results", required=True)
    sc.add_argument("runs", nargs="*", help="llm:<name>=out.jsonl, veto:<name>=out.jsonl or table:<name>=out.csv")
    args = ap.parse_args()
    {"train": train, "stage": stage, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
