"""Task 1: full-scale hourly veto dataset from the clean 2019-winner port (`models/signature-clean`) on A-train.

Subcommands:
  oof    Compute 5-fold GroupKFold OOF predictions of `signature-clean` on every A-train stay (excluding post-window
         septic rows t > t_sepsis + 3) and save <out>/a-train-oof.parquet + summary stats.
  build  Build SFT train/val, GRPO prompt pool, and B-sample veto prompts from the alarm rows:
           <out>/sft-train.jsonl, sft-val.jsonl, grpo-prompts.jsonl, stats.json
         and (with --b-hours and --b-table) <out>/b-veto-prompts.jsonl for scoring on the M sample.

  python competition/sepsis/veto_port_data.py oof --out data/port-veto
  python competition/sepsis/veto_port_data.py build --out data/port-veto --b-hours data/m-official/hours.csv \
      --b-table data/m-official/signature-clean.csv
"""

import argparse
import contextlib
import json
import random
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from official import DT_EARLY, DT_LATE, DT_OPTIMAL, load_stays, normalized, utility_rows
from signature_entry import LGBM, TIME
from signature_entry import features as sig_features
from sklearn.model_selection import GroupKFold
from stage_2019 import HERE, LABS, MEASURED, SYSTEM, VITALS, WINDOW_H, fmt, latest, render

TASK = """An hourly sepsis screener (LightGBM on chart values, rolling stats and path signatures) has raised a sepsis
alarm for this patient: risk score {score:.2f}, alarm threshold {threshold:.2f}. Keep the alarm, or veto it. Veto only
when the chart shows that sepsis has not started in the last few hours and is unlikely to start within the next 12
hours: a missed sepsis costs far more than a false alarm.

Answer with one JSON object only, no other text: {{"decision": "alarm" to keep it or "hold" to veto it, "reason": one or
two sentences citing the chart values behind the decision}}."""

NAMED = {
    "HR": "HR",
    "Temp": "temp",
    "Resp": "RR",
    "MAP": "MAP",
    "SBP": "SBP",
    "O2Sat": "SpO2",
    "WBC": "WBC",
    "Lactate": "lactate",
    "Creatinine": "creatinine",
    "Platelets": "platelets",
    "BUN": "BUN",
    "Bilirubin_total": "bilirubin",
}
RANGES = {c: (lo, hi) for c, _, lo, hi in VITALS if lo is not None} | {c: (lo, hi) for c, _, _, lo, hi in LABS}
LABELS = {c: name for c, name, _, _ in VITALS} | {c: name for c, name, _, _, _ in LABS}


def veto_prompt(chart, score, threshold=0.50):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{TASK.format(score=score, threshold=threshold)}\n\n<chart>\n{chart}\n</chart>"},
    ]


def veto_target(keep, last, score):
    """Target JSON for veto SFT: always cites numeric values present in the chart and never contradicts decision."""
    abnormal = [c for c in NAMED if c in last and c in RANGES and not RANGES[c][0] <= last[c] <= RANGES[c][1]]
    present = [c for c in NAMED if c in last]
    if not present:
        present = [c for c in MEASURED if c in last]
    if keep:
        shown = abnormal[:4] if abnormal else present[:4]
    else:
        shown = present[:4]
    cited = ", ".join(f"{NAMED.get(c, LABELS.get(c, c))} {fmt(float(last[c]))}" for c in shown[:4])
    if not cited:
        cited = f"screener score {score:.2f}"
    if keep:
        if abnormal:
            reason = (
                f"Latest {cited} with screener score {score:.2f}: these findings fit evolving sepsis within the "
                "alert window, so keep the alarm."
            )
        else:
            reason = (
                f"Latest {cited} are near normal, but the trend and screener score {score:.2f} still fit early "
                "sepsis; keep the alarm."
            )
    elif abnormal:
        reason = (
            f"Latest {cited} show abnormalities without an acute sepsis picture requiring an alarm now; "
            "veto the alarm and keep monitoring."
        )
    else:
        reason = f"Latest {cited} are within normal limits with no acute sepsis pattern; veto the alarm."
    return json.dumps({"decision": "alarm" if keep else "hold", "reason": reason})


class FastStay:
    """Pre-parsed single ICU stay for fast rendering byte-identical to stage_2019.render() and latest()."""

    __slots__ = ("age", "sex", "band", "hours", "vital_lines", "lab_lines", "measured")

    def __init__(self, stay):
        self.age = float(stay.Age.iloc[0])
        self.sex = int(stay.Gender.iloc[0])
        self.band = f"{int(self.age // 10) * 10}s" if self.age < 90 else "90+"
        self.hours = stay.ICULOS.to_numpy(int)
        n = len(stay)
        v_cols = [(name, stay[col].to_numpy(float)) for col, name, _, _ in VITALS]
        l_cols = [(name, unit, low, high, stay[col].to_numpy(float)) for col, name, unit, low, high in LABS]
        self.measured = {c: stay[c].to_numpy(float) for c in MEASURED}
        self.vital_lines = []
        self.lab_lines = []
        for i in range(n):
            h = int(self.hours[i])
            vl = []
            for name, arr in v_cols:
                val = arr[i]
                if not np.isnan(val):
                    vl.append(f"+{h:03d}:00  VITAL {name} {fmt(float(val))}")
            ll = []
            for name, unit, low, high, arr in l_cols:
                val = arr[i]
                if not np.isnan(val):
                    flag = " (abnormal)" if not low <= val <= high else ""
                    ll.append(f"+{h:03d}:00  LAB   {name} {fmt(float(val))}{' ' + unit if unit else ''}{flag}")
            self.vital_lines.append(vl)
            self.lab_lines.append(ll)

    def render(self, cut):
        lo = int(np.searchsorted(self.hours, cut - WINDOW_H, side="right"))
        hi = int(np.searchsorted(self.hours, cut, side="right"))
        lines = []
        for i in range(lo, hi):
            if (cut - int(self.hours[i])) % 2 == 0:
                lines.extend(self.vital_lines[i])
            lines.extend(self.lab_lines[i])
        head = (
            f"Patient: {'M' if self.sex else 'F'}, age band {self.band}\nAdmission: ICU\nChart shown: the "
            f"{min(cut, WINDOW_H)} hours up to hour {cut} of the ICU stay (times are hours since ICU admission)"
        )
        return head + "\n\n" + "\n".join(lines)

    def latest(self, cut):
        lo = int(np.searchsorted(self.hours, cut - WINDOW_H, side="right"))
        hi = int(np.searchsorted(self.hours, cut, side="right"))
        out = {}
        for c, arr in self.measured.items():
            seg = arr[lo:hi]
            idx = np.flatnonzero(~np.isnan(seg))
            if len(idx):
                out[c] = float(seg[idx[-1]])
        return out


def run_oof(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(args.model) / "meta.json").read_text(encoding="utf-8"))
    a_train = sorted(pd.read_csv(Path(args.train_split) / "tabular-A-train-all.csv").pid)
    frame = load_stays("A", a_train)
    frame["row"] = frame.groupby("pid").cumcount()

    x = sig_features(frame)
    if meta.get("no_time"):
        x = x.drop(columns=TIME)
    if meta.get("no_counts"):
        x = x.drop(columns=[c for c in x.columns if c.startswith("count8_")])
    x = x[meta["features"]]
    if meta.get("impute"):
        x = x.fillna(x.median().fillna(0.0))

    labels, pids = frame.SepsisLabel.to_numpy(), frame.pid.to_numpy()
    u_alarm, u_hold, best = utility_rows(labels, pids)
    y = u_alarm - u_hold
    oof = np.zeros(len(x))
    for fold_train, fold_test in GroupKFold(5).split(x, y, groups=pids):
        model = lgb.LGBMRegressor(**LGBM).fit(x.iloc[fold_train], y[fold_train])
        oof[fold_test] = model.predict(x.iloc[fold_test])

    threshold = float(meta["threshold"])
    scale = float(meta["scale"])
    prob = 1.0 / (1.0 + np.exp(-(oof - threshold) / scale))

    first = frame[frame.SepsisLabel == 1].groupby("pid").row.min()
    t_sepsis = (first - DT_OPTIMAL).reindex(frame.pid).to_numpy()
    septic = ~np.isnan(t_sepsis)
    hbo = np.where(septic, t_sepsis - frame.row.to_numpy(), np.nan)
    # Match M/official.py: cut septic stays after t_sepsis + 3 (where utility of alarm and hold are both 0)
    keep_row = (~septic) | (hbo >= -DT_LATE)

    tbl = pd.DataFrame(
        {
            "pid": frame.pid,
            "row": frame.row,
            "cut": frame.ICULOS.astype(int),
            "SepsisLabel": frame.SepsisLabel.astype(int),
            "septic": septic.astype(int),
            "hbo": hbo,
            "u_alarm": u_alarm,
            "u_hold": u_hold,
            "gain": oof,
            "prob": prob,
            "alarm": oof >= threshold,
        }
    )
    tbl = tbl[keep_row].reset_index(drop=True)
    tbl["true_alarm"] = ((tbl.septic == 1) & (tbl.hbo <= -DT_EARLY) & (tbl.hbo >= -DT_LATE)).astype(int)
    tbl.to_parquet(out / "a-train-oof.parquet", index=False)

    alarms = tbl[tbl.alarm]
    stats = {
        "model": str(args.model),
        "threshold": threshold,
        "scale": scale,
        "oof_utility_check": round(normalized(u_alarm, u_hold, best, oof >= threshold), 4),
        "total_rows_kept": len(tbl),
        "total_patients": int(tbl.pid.nunique()),
        "alarm_rows": len(alarms),
        "alarm_patients": int(alarms.pid.nunique()),
        "true_alarm_rows": int(alarms.true_alarm.sum()),
        "false_alarm_rows": int((alarms.true_alarm == 0).sum()),
        "early_septic_alarm_rows": int(((alarms.septic == 1) & (alarms.true_alarm == 0)).sum()),
        "non_septic_alarm_rows": int((alarms.septic == 0).sum()),
        "true_alarm_share": round(float(alarms.true_alarm.mean()), 4),
        "true_alarm_patients": int(alarms[alarms.true_alarm == 1].pid.nunique()),
    }
    (out / "oof-stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=1))


def build(args):
    out = Path(args.out)
    tbl = pd.read_parquet(out / "a-train-oof.parquet")
    alarms = tbl[tbl.alarm].copy()
    if args.every > 1:
        # Optional stride per patient to reduce adjacent-hour redundancy while keeping the exact true/false mix
        alarms["alarm_idx"] = alarms.groupby("pid").cumcount()
        alarms = alarms[alarms.alarm_idx % args.every == 0].drop(columns=["alarm_idx"])
    alarms = alarms.reset_index(drop=True)

    rng = random.Random(args.seed)
    pids = sorted(alarms.pid.unique())
    rng.shuffle(pids)
    val_pids = set(pids[: round(len(pids) * args.val_share)])

    if args.max_train > 0:
        train_df = alarms[~alarms.pid.isin(val_pids)]
        val_df = alarms[alarms.pid.isin(val_pids)]
        if len(train_df) > args.max_train:
            # Uniform random subsample of train alarm hours preserves the exact real mix of true vs false alarms
            train_df = train_df.sample(n=args.max_train, random_state=args.seed)
        if args.max_val > 0 and len(val_df) > args.max_val:
            val_df = val_df.sample(n=args.max_val, random_state=args.seed + 1)
        alarms = pd.concat([train_df, val_df], ignore_index=True)

    frame = load_stays("A", set(alarms.pid))
    raw_stays = dict(iter(frame.groupby("pid")))
    stays = {pid: FastStay(g) for pid, g in raw_stays.items()}

    order = list(alarms.itertuples(index=False))
    rng.shuffle(order)

    # Sanity check byte-for-byte identity with stage_2019.render/latest on the first 20 rows
    for r in order[:20]:
        raw = raw_stays[r.pid]
        fast = stays[r.pid]
        assert fast.render(int(r.cut)) == render(raw, int(r.cut), float(raw.Age.iloc[0]), int(raw.Gender.iloc[0]))
        assert fast.latest(int(r.cut)) == {k: float(v) for k, v in latest(raw, int(r.cut)).items()}

    counts = {"train": [0, 0], "val": [0, 0]}
    empty_last = 0
    with contextlib.ExitStack() as stack:
        files = {
            name: stack.enter_context(open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n"))
            for name in ("sft-train", "sft-val", "grpo-prompts")
        }
        for r in order:
            fast = stays[r.pid]
            chart = fast.render(int(r.cut))
            last = fast.latest(int(r.cut))
            if not last:
                empty_last += 1
            keep = bool(r.true_alarm)
            msgs = veto_prompt(chart, float(r.prob), 0.50)
            answer = {"role": "assistant", "content": veto_target(keep, last, float(r.prob))}
            split = "val" if r.pid in val_pids else "train"
            counts[split][int(keep)] += 1
            files["sft-val" if split == "val" else "sft-train"].write(json.dumps({"messages": msgs + [answer]}) + "\n")
            if split == "train":
                hbo = None if pd.isna(r.hbo) else float(r.hbo)
                files["grpo-prompts"].write(
                    json.dumps(
                        {
                            "case_id": f"{r.pid}@h{int(r.cut)}",
                            "label": int(r.septic),
                            "hbo": hbo,
                            "true_alarm": int(keep),
                            "score": round(float(r.prob), 4),
                            "u_alarm": round(float(r.u_alarm), 4),
                            "u_hold": round(float(r.u_hold), 4),
                            "prompt": msgs,
                        }
                    )
                    + "\n"
                )

    b_stats = None
    if args.b_hours and args.b_table:
        hours = pd.read_csv(args.b_hours)
        table = pd.read_csv(args.b_table)
        merged = hours.merge(table, on=["pid", "row"], how="inner", validate="1:1")
        b_alarms = merged[merged.alarm_y].copy() if "alarm_y" in merged.columns else merged[merged.alarm].copy()
        b_frame = load_stays("B", set(b_alarms.pid))
        b_stays = {pid: FastStay(g) for pid, g in b_frame.groupby("pid")}
        n_b = 0
        with open(out / "b-veto-prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in b_alarms.itertuples(index=False):
                chart = b_stays[r.pid].render(int(r.cut))
                f.write(
                    json.dumps(
                        {
                            "case_id": f"{r.pid}@h{int(r.cut)}",
                            "prompt": veto_prompt(chart, float(r.prob), 0.50),
                        }
                    )
                    + "\n"
                )
                n_b += 1
        b_stats = {"b_alarm_rows": n_b, "b_alarm_patients": int(b_alarms.pid.nunique())}

    stats = {
        "every": args.every,
        "max_train": args.max_train,
        "max_val": args.max_val,
        "val_share": args.val_share,
        "seed": args.seed,
        "empty_last_rows": empty_last,
        "train_patients": int(alarms[~alarms.pid.isin(val_pids)].pid.nunique()),
        "val_patients": int(alarms[alarms.pid.isin(val_pids)].pid.nunique()),
        "sft_train": {
            "total": sum(counts["train"]),
            "false_alarms": counts["train"][0],
            "true_alarms": counts["train"][1],
            "true_alarm_share": round(counts["train"][1] / max(1, sum(counts["train"])), 4),
        },
        "sft_val": {
            "total": sum(counts["val"]),
            "false_alarms": counts["val"][0],
            "true_alarms": counts["val"][1],
            "true_alarm_share": round(counts["val"][1] / max(1, sum(counts["val"])), 4),
        },
        "b_eval": b_stats,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    oo = sub.add_parser("oof")
    oo.add_argument("--out", required=True)
    oo.add_argument("--model", default=str(HERE / "models" / "signature-clean"))
    oo.add_argument("--train-split", default="data/f-fold")
    bd = sub.add_parser("build")
    bd.add_argument("--out", required=True)
    bd.add_argument("--val-share", type=float, default=0.10)
    bd.add_argument("--every", type=int, default=1, help="keep every Nth alarm hour per patient")
    bd.add_argument("--max-train", type=int, default=0, help="cap train rows by uniform sampling (0 = all)")
    bd.add_argument("--max-val", type=int, default=0, help="cap val rows by uniform sampling (0 = all)")
    bd.add_argument("--seed", type=int, default=0)
    bd.add_argument("--b-hours", help="data/m-official/hours.csv")
    bd.add_argument("--b-table", help="data/m-official/signature-clean.csv")
    args = ap.parse_args()
    {"oof": run_oof, "build": build}[args.cmd](args)


if __name__ == "__main__":
    main()
