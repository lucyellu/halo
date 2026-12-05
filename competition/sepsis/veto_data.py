"""Tasks H and I: the veto prompt and its data. The LLM sees only charts XGBoost alarmed on and keeps or vetoes the alarm.

A-train: every one of the 16,269 A-train charts (one per patient) is scored out-of-fold by the values-only XGBoost of
xgb_values.py (same folds, same parameters, so the same scores); the charts at or over its threshold form the veto
set at their real mix of true and false alarms. Patients are split into train and validation. Targets: keep
("alarm") on a septic chart, veto ("hold") on any other, with stage_2019's templated reason citing the latest values.
B: the charts of <fold>/eval-B.jsonl that XGBoost alarmed on, with the veto prompt, for vLLM eval.

  python competition/sepsis/veto_data.py --data data/f-fold --out data/i-veto

Writes <out>/{sft-train,sft-val,grpo-prompts,eval-veto-B}.jsonl and <out>/stats.json.
"""

import argparse
import contextlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from stage_2019 import HERE, SYSTEM, latest, render, target
from xgb_values import feature_columns, fit

TASK = """A tabular risk model (XGBoost on this chart's values) has raised a sepsis alarm for this patient: risk
{score:.2f}, alarm threshold {threshold:.2f}. Keep the alarm, or veto it. Veto only when the chart shows that sepsis has
not started in the last few hours and is unlikely to start within the next 12 hours: a missed sepsis costs far more
than a false alarm.

Answer with one JSON object only, no other text: {{"decision": "alarm" to keep it or "hold" to veto it, "reason": one or
two sentences citing the chart values behind the decision}}."""


def prompt(chart, score, threshold):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{TASK.format(score=score, threshold=threshold)}\n\n<chart>\n{chart}\n</chart>"},
    ]


def oof_scores(train):
    """Out-of-fold scores exactly as xgb_values.py computes them."""
    cols = feature_columns(train)
    x, y = train[cols].fillna(train[cols].median()), train.label.to_numpy()
    oof = np.zeros(len(train))
    for fold_train, fold_test in GroupKFold(5).split(x, y, groups=train.pid):
        oof[fold_test] = fit(x.iloc[fold_train], y[fold_train]).predict_proba(x.iloc[fold_test])[:, 1]
    return oof


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="stage_2019 + xgb_values output folder (has fold/)")
    ap.add_argument("--meta", default=str(HERE / "models" / "xgb-values" / "meta.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-share", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    threshold = meta["threshold"]

    train = pd.read_csv(data / "tabular-A-train-all.csv")
    train["oof"] = oof_scores(train)
    alarms = train[train.oof >= threshold].reset_index(drop=True)
    rng = random.Random(args.seed)
    pids = sorted(alarms.pid.unique())
    rng.shuffle(pids)
    val_pids = set(pids[: round(len(pids) * args.val_share)])

    frame = pd.read_parquet(HERE / "data" / "ch2019-setA.parquet")
    stays = dict(iter(frame[frame.pid.isin(set(alarms.pid))].groupby("pid")))
    stack = contextlib.ExitStack()
    files = {name: stack.enter_context(open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n"))  # noqa: SIM115 (closed by the ExitStack)
             for name in ("sft-train", "sft-val", "grpo-prompts")}  # fmt: skip
    counts = {"train": [0, 0], "val": [0, 0]}
    order = list(alarms.itertuples())
    rng.shuffle(order)
    for r in order:
        stay = stays[r.pid]
        hbo = None if pd.isna(r.hbo) else float(r.hbo)
        msgs = prompt(render(stay, r.cut, r.age, r.sex), r.oof, threshold)
        answer = {"role": "assistant", "content": target(r.label, latest(stay, r.cut))}
        split = "val" if r.pid in val_pids else "train"
        counts[split][r.label] += 1
        files["sft-val" if split == "val" else "sft-train"].write(json.dumps({"messages": msgs + [answer]}) + "\n")
        if split == "train":
            files["grpo-prompts"].write(json.dumps({"case_id": f"{r.pid}@h{r.cut}", "label": int(r.label),
                                                    "hbo": hbo, "prompt": msgs}) + "\n")  # fmt: skip
    stack.close()

    n_b = {"alarms": 0, "septic": 0}
    with open(out / "eval-veto-B.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for line in (data / "fold" / "eval-B.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["xgb_alarm"]:
                n_b["alarms"] += 1
                n_b["septic"] += row["label"]
                row["prompt"] = prompt(row["chart"], row["xgb"], threshold)
                f.write(json.dumps(row) + "\n")

    stats = {
        "threshold": threshold,
        "a_train_charts": len(train),
        "a_train_septic": int(train.label.sum()),
        "xgb_alarms": len(alarms),
        "true_alarm_share": round(float(alarms.label.mean()), 4),
        "sft_train": {"false_alarms": counts["train"][0], "true_alarms": counts["train"][1]},
        "sft_val": {"false_alarms": counts["val"][0], "true_alarms": counts["val"][1]},
        "eval_veto_B": n_b,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
