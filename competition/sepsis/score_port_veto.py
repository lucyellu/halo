"""Task 3: score veto models sitting behind the clean signature screener on identical draws:
- Full B sample reweighted to B's real 5.7% mix (official 2019 utility, sensitivity, FA/pt-day, alerts/nurse/shift)
- Simulated ICU units (200 paired draws of 500 patients, paired wins vs screener alone)
- SIRS look-alike slice (non-septic B patients with SIRS >= 2)

  python competition/sepsis/score_port_veto.py \
      --hours data/m-official/hours.csv \
      --screener data/m-official/signature-clean.csv \
      --out competition/results/port-veto/score.json \
      base=data/port-veto/eval-base/b-veto.jsonl sft=data/port-veto/eval-sft/b-veto.jsonl ...
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from official import _best_mask, load_stays, read_replies, report_row, utility_rows
from replay import EARLY_H, LATE_H, replay_metrics
from units import NURSE_PATIENTS, SHIFT_H, UNITS, expected_rate, patients, per_patient, sample_unit, summarize, unit_metrics

NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def sirs_flags_hourly(frame: pd.DataFrame) -> np.ndarray:
    """True on every hourly row where forward-filled latest values in the last 24 h meet SIRS >= 2."""
    cols = ["Temp", "HR", "Resp", "PaCO2", "WBC"]
    ff = frame.groupby("pid", sort=False)[cols].ffill(limit=23)
    temp = (ff["Temp"] > 38) | (ff["Temp"] < 36)
    hr = ff["HR"] > 90
    resp = (ff["Resp"] > 20) | (ff["PaCO2"] < 32)
    wbc = (ff["WBC"] > 12) | (ff["WBC"] < 4)
    return (temp.fillna(False).astype(int) + hr.fillna(False).astype(int) + resp.fillna(False).astype(int) + wbc.fillna(False).astype(int)).to_numpy() >= 2


def score_units_vs_screener(hours, systems, n=500, seeds=200):
    pool = patients(hours.pid.unique())
    septic = pool.septic.to_numpy()
    stats = {name: per_patient(hours, pred, pool) for name, (_, pred, _) in systems.items()}
    report = {}
    for unit in UNITS:
        draws = [sample_unit(pool, unit, n, seed) for seed in range(seeds)]
        per = {name: [unit_metrics(s, septic, idx) for idx in draws] for name, s in stats.items()}
        base = [m["utility"] for m in per["screener_alone"]]
        report[unit] = {"expected_septic_rate": round(expected_rate(pool, unit), 4)}
        for name, ms in per.items():
            diff = [m["utility"] - b for m, b in zip(ms, base, strict=True)]
            report[unit][name] = summarize(
                [
                    m
                    | {
                        "utility_minus_screener": d,
                        "beats_screener": float(d > 0),
                        "ties_or_beats_screener": float(d >= 0),
                    }
                    for m, d in zip(ms, diff, strict=True)
                ]
            )
    return report


def sirs_lookalike_metrics(hours, sirs_row, pred, alarm):
    """Non-septic patients who meet SIRS >= 2 at least once during their stay (the sepsis look-alike cohort)."""
    non_mask = (hours.septic == 0).to_numpy()
    sirs_pids = set(hours.loc[non_mask & sirs_row, "pid"].unique())
    sub_mask = hours.pid.isin(sirs_pids).to_numpy()
    sub = hours[sub_mask]
    p_sub = pred[sub_mask]
    a_sub = alarm[sub_mask]
    sirs_h_mask = non_mask & sirs_row

    non_hours = int(p_sub.sum())
    scr_hours = int(a_sub.sum())
    total_days = len(sub) / 24.0
    ever_alarmed = sub.assign(kept=p_sub).groupby("pid").kept.any().mean()
    sirs_h_kept = int(pred[sirs_h_mask].sum())
    sirs_h_scr = int(alarm[sirs_h_mask].sum())
    return {
        "sirs_non_septic_patients": len(sirs_pids),
        "screener_alarm_hours": scr_hours,
        "kept_alarm_hours": non_hours,
        "vetoes_on_lookalikes": scr_hours - non_hours,
        "false_alarm_reduction_pct": round(100.0 * (scr_hours - non_hours) / max(1, scr_hours), 2),
        "false_alarms_per_patient_day": round(non_hours / max(total_days, 1e-9), 3),
        "alerts_per_nurse_per_shift": round(non_hours / max(len(sub), 1) * SHIFT_H * NURSE_PATIENTS, 3),
        "ever_alarmed_share": round(float(ever_alarmed), 4),
        "sirs_hours_screener_alarms": sirs_h_scr,
        "sirs_hours_kept_alarms": sirs_h_kept,
        "sirs_hours_reduction_pct": round(100.0 * (sirs_h_scr - sirs_h_kept) / max(1, sirs_h_scr), 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", required=True)
    ap.add_argument("--screener", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--gate", nargs="*", default=[], help="name=tau_p_veto")
    ap.add_argument("runs", nargs="*", help="name=b-veto.jsonl")
    args = ap.parse_args()

    hours = pd.read_csv(args.hours)
    scr = pd.read_csv(args.screener)
    m = hours.merge(scr, on=["pid", "row"], how="inner", validate="1:1")
    prob_scr = m.prob.to_numpy()
    alarm_scr = (m.alarm_y if "alarm_y" in m.columns else m.alarm).to_numpy(bool)
    keys = (m.pid + "@h" + m.cut.astype(str)).to_numpy()
    in_window = ((m.septic == 1) & (m.onset - m.cut <= EARLY_H) & (m.onset - m.cut >= -LATE_H)).to_numpy()

    # Load full B stays to compute exact SIRS >= 2 flags per hourly row
    b_frame = load_stays("B", set(m.pid.unique()))
    b_frame["row"] = b_frame.groupby("pid").cumcount()
    b_frame["sirs"] = sirs_flags_hourly(b_frame)
    sirs_row = m[["pid", "row"]].merge(b_frame[["pid", "row", "sirs"]], on=["pid", "row"], how="left").sirs.fillna(False).to_numpy(bool)

    gates = dict(g.split("=", 1) for g in args.gate)
    systems = {"screener_alone": (prob_scr, alarm_scr, {"vetoes": 0, "vetoes_right": 0, "vetoes_wrong": 0})}

    for spec in args.runs:
        name, path = spec.split("=", 1)
        replies = read_replies(path)
        missing = [k for k, a in zip(keys, alarm_scr, strict=True) if a and k not in replies]
        if missing:
            raise ValueError(f"{name}: missing {len(missing)} alarm replies, e.g. {missing[0]}")
        # Ungated veto: greedy first decision token (p_veto > 0.5, or parsed hold if ok)
        veto = np.array(
            [
                a and ((replies[k]["p_veto"] or 0.0) > 0.5)
                for k, a in zip(keys, alarm_scr, strict=True)
            ]
        )
        kept = alarm_scr & ~veto
        prob = np.where(kept, 0.5 + prob_scr / 2.0, prob_scr / 2.0)
        v_wrong = int((veto & in_window).sum())
        v_tot = int(veto.sum())
        # Quick reason sanity stats on all replies
        ok_n = sum(1 for r in replies.values() if r.get("ok"))
        has_num = sum(1 for r in replies.values() if NUM_RE.search(r.get("reply", "")))
        extra = {
            "vetoes": v_tot,
            "vetoes_right": v_tot - v_wrong,
            "vetoes_wrong": v_wrong,
            "veto_precision": round((v_tot - v_wrong) / max(1, v_tot), 4) if v_tot else None,
            "parse_rate": round(ok_n / max(1, len(replies)), 4),
            "reason_has_number_rate": round(has_num / max(1, len(replies)), 4),
        }
        systems[name] = (prob, kept, extra)

        if name in gates:
            tau = float(gates[name])
            gveto = np.array([a and ((replies[k]["p_veto"] or 0.0) >= tau) for k, a in zip(keys, alarm_scr, strict=True)])
            gkept = alarm_scr & ~gveto
            gprob = np.where(gkept, 0.5 + prob_scr / 2.0, prob_scr / 2.0)
            gv_wrong = int((gveto & in_window).sum())
            gv_tot = int(gveto.sum())
            systems[f"{name}_gated"] = (
                gprob,
                gkept,
                {
                    "tau": tau,
                    "vetoes": gv_tot,
                    "vetoes_right": gv_tot - gv_wrong,
                    "vetoes_wrong": gv_wrong,
                    "veto_precision": round((gv_tot - gv_wrong) / max(1, gv_tot), 4) if gv_tot else None,
                },
            )

    full_b = {}
    sirs_slice = {}
    for name, (prob, pred, extra) in systems.items():
        row = report_row(m, prob, pred)
        # Reweighted alerts/nurse/shift at B's mix
        n_non = m[m.septic == 0].pid.nunique()
        w = np.where(m.septic == 1, 1.0, (20000 - 1142) / max(1, n_non))
        ans = float((pred.astype(float) * w).sum() / w.sum() * SHIFT_H * NURSE_PATIENTS)
        row["alerts_per_nurse_per_shift_B_mix"] = round(ans, 3)
        full_b[name] = row | extra
        sirs_slice[name] = sirs_lookalike_metrics(m, sirs_row, pred, alarm_scr)

    units_report = score_units_vs_screener(m, systems, n=args.n, seeds=args.seeds)

    report = {
        "screener": args.screener,
        "full_B_sample": full_b,
        "sirs_lookalike_slice": sirs_slice,
        "units": units_report,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    # Print concise summary table
    for name, r in full_b.items():
        tb = units_report["typical_B"][name]
        sl = sirs_slice[name]
        print(
            f"{name:18s} | B-mix={r['utility_B_mix']:+.4f} | sens={r['sensitivity']:.4f} | "
            f"FA/day={r['false_alarms_per_patient_day']:.2f} | alerts/nurse={tb['alerts_per_nurse_per_shift']['mean']:.2f} | "
            f"wins={tb['beats_screener']['mean']*100:5.1f}% | SIRS-FA-red={sl['false_alarm_reduction_pct']:5.1f}% | "
            f"vetoes={r['vetoes']}"
        )


if __name__ == "__main__":
    main()
