"""Task 4: calibrate the D-trained gpt-oss-20b alone by tuning a P(alarm) threshold on hospital A-test
(maximizing official 2019 utility at A-test's real septic mix), then applying that threshold unchanged on hospital B.

  python competition/sepsis/calibrate_d.py stage --out data/cal-d [--n-controls 600] [--every 2]
  python competition/sepsis/calibrate_d.py score --a-hours data/cal-d/hours-A.csv --a-replies data/cal-d/d-A.jsonl \
      --b-dir data/m-official --b-replies data/m-official/d.jsonl --out competition/results/cal-d/cal-d.json
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from official import DT_LATE, DT_OPTIMAL, _best_mask, load_stays, read_replies, report_row, utility_rows
from stage_2019 import HERE, SYSTEM, TASK, render
from units import score_units


def stage(args):
    pts = pd.read_csv(HERE / "data" / "ch2019-patients.csv")
    a_train = set(pd.read_csv(Path(args.train_split) / "tabular-A-train-all.csv").pid)
    a_test = pts[(pts.set == "A") & ~pts.pid.isin(a_train)]
    controls = sorted(a_test[a_test.septic == 0].pid)
    random.Random(args.seed).shuffle(controls)
    picked = a_test[a_test.septic.eq(1) | a_test.pid.isin(controls[: args.n_controls])]
    frame = load_stays("A", set(picked.pid))
    frame["row"] = frame.groupby("pid").cumcount()
    first = frame[frame.SepsisLabel == 1].groupby("pid").row.min()
    t_sepsis = (first - DT_OPTIMAL).reindex(frame.pid).to_numpy()
    keep = np.isnan(t_sepsis) | (frame.row.to_numpy() <= t_sepsis + DT_LATE)
    frame = frame[keep].reset_index(drop=True)
    frame["septic"] = frame.groupby("pid").SepsisLabel.transform("max")
    frame["onset"] = frame.pid.map(picked.set_index("pid").first_label_hour + 6)
    frame["cut"] = frame.ICULOS
    frame["asked"] = frame.row % args.every == 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["pid", "row", "cut", "SepsisLabel", "septic", "onset", "asked"]
    frame[cols].to_csv(out / "hours-A.csv", index=False)

    stays = dict(iter(frame.groupby("pid")))
    full = dict(iter(load_stays("A", set(picked.pid)).groupby("pid")))
    n_prompts = 0
    with open(out / "llm-prompts-A.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for pid, stay in stays.items():
            raw = full[pid]
            age, sex = float(raw.Age.iloc[0]), int(raw.Gender.iloc[0])
            for r in stay[stay.asked].itertuples():
                chart = render(raw, int(r.cut), age, sex)
                user = f"{TASK}\n\n<chart>\n{chart}\n</chart>"
                chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
                f.write(json.dumps({"case_id": f"{pid}@h{int(r.cut)}", "prompt": chat}) + "\n")
                n_prompts += 1

    septic = frame.groupby("pid").septic.first()
    stats = {
        "a_test_total_non_septic": int((a_test.septic == 0).sum()),
        "a_test_total_septic": int((a_test.septic == 1).sum()),
        "sampled_patients": len(septic),
        "sampled_septic": int(septic.sum()),
        "sampled_non_septic": int((septic == 0).sum()),
        "rows": len(frame),
        "prompts": n_prompts,
        "every": args.every,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats))


def hourly_p_alarm(hours, replies_path):
    replies = read_replies(replies_path)
    keys = (hours.pid + "@h" + hours.cut.astype(str)).to_numpy()
    p = pd.Series([1.0 - replies[k]["p_veto"] if a else np.nan for k, a in zip(keys, hours.asked, strict=True)])
    missing = int(hours.asked.sum() - p.notna().sum())
    if missing:
        raise ValueError(f"{replies_path}: {missing} asked hours have no reply or no p_veto")
    return p.groupby(hours.pid).ffill().to_numpy()


def weighted_utility(hours, pred, total_non_septic):
    n_non = hours[hours.septic == 0].pid.nunique()
    weight = np.where(hours.septic == 1, 1.0, total_non_septic / max(1, n_non))
    u_alarm, u_hold, _ = utility_rows(hours.SepsisLabel.to_numpy(), hours.pid.to_numpy())
    best_rows = np.where(_best_mask(hours), u_alarm, u_hold)
    return float(((np.where(pred, u_alarm, u_hold) - u_hold) * weight).sum() / ((best_rows - u_hold) * weight).sum())


def score(args):
    a_hours = pd.read_csv(args.a_hours)
    a_stats = json.loads(Path(args.a_hours).with_name("stats.json").read_text(encoding="utf-8"))
    p_a = hourly_p_alarm(a_hours, args.a_replies)

    grid = np.unique(np.concatenate([np.round(np.linspace(0.05, 0.99, 95), 3), np.quantile(p_a, np.linspace(0.5, 0.995, 100))]))
    curve = [{"tau": round(float(g), 6), "a_utility_mix": round(weighted_utility(a_hours, p_a >= g, a_stats["a_test_total_non_septic"]), 4),
              "a_alarm_rate": round(float((p_a >= g).mean()), 4)} for g in grid]
    best = max(curve, key=lambda r: r["a_utility_mix"])
    tau = best["tau"]

    b_dir = Path(args.b_dir)
    b_hours = pd.read_csv(b_dir / "hours.csv")
    p_b = hourly_p_alarm(b_hours, args.b_replies)

    b_uncal = report_row(b_hours, p_b, p_b >= 0.5)
    b_cal = report_row(b_hours, p_b, p_b >= tau)

    systems = {
        "xgb_alone": (b_hours.score.to_numpy(), b_hours.alarm.to_numpy(), {}),
        "d_uncal": (p_b, p_b >= 0.5, {}),
        "d_cal": (p_b, p_b >= tau, {}),
    }
    if args.screener_table:
        t = b_hours[["pid", "row"]].merge(pd.read_csv(args.screener_table), on=["pid", "row"], how="left", validate="1:1")
        systems["screener"] = (t.prob.to_numpy(), t.alarm.to_numpy(bool), {})
    units_report, _ = score_units(b_hours, systems, n=500, seeds=200)

    report = {
        "tau": tau,
        "a_test_at_0.5": round(weighted_utility(a_hours, p_a >= 0.5, a_stats["a_test_total_non_septic"]), 4),
        "a_test_at_tau": best["a_utility_mix"],
        "a_test_alarm_rate_at_tau": best["a_alarm_rate"],
        "b_uncalibrated": b_uncal,
        "b_calibrated": b_cal,
        "b_alarm_rate_uncal": round(float((p_b >= 0.5).mean()), 4),
        "b_alarm_rate_cal": round(float((p_b >= tau).mean()), 4),
        "units": units_report,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "units"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stage")
    st.add_argument("--out", required=True)
    st.add_argument("--train-split", default="data/f-fold")
    st.add_argument("--n-controls", type=int, default=600)
    st.add_argument("--every", type=int, default=2)
    st.add_argument("--seed", type=int, default=0)
    sc = sub.add_parser("score")
    sc.add_argument("--a-hours", required=True)
    sc.add_argument("--a-replies", required=True)
    sc.add_argument("--b-dir", default="data/m-official")
    sc.add_argument("--b-replies", default="data/m-official/d.jsonl")
    sc.add_argument("--screener-table")
    sc.add_argument("--out", required=True)
    args = ap.parse_args()
    {"stage": stage, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
