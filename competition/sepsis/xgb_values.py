"""Task F: a values-only XGBoost risk model on the 2019 A-train charts, and its score as one line in the LLM prompt.

Features are the chart's values only: last/min/max/mean of each variable over the 24 h window, age, sex and the ICU
hour. No measurement counts, and missing values are filled with the A-train median, so "was it measured" is no
feature either. The A-train scores are out-of-fold (GroupKFold by patient), so the SFT rows see the score the model
gives charts it never trained on; B is scored by the model fit on all of A-train. The alarm threshold maximizes
reward v6 on the out-of-fold A-train scores.

  python competition/sepsis/xgb_values.py --data data/f-fold --model-dir competition/sepsis/models/xgb-values \
      --results competition/results/f-fold/xgb

Writes <data>/fold/{sft-train,grpo-prompts,eval-B}.jsonl (prompts with the score line), <model-dir>/{model.json,meta.json} and
<results>/{xgb_metrics.json,scores-B.csv}. Fits in well under a minute on a laptop CPU.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from board import summarize
from reward import balanced_score, utility
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

PARAMS = {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
          "min_child_weight": 5, "tree_method": "hist", "random_state": 0, "n_jobs": 4}  # fmt: skip
SCORE_LINE = "Tabular risk model (XGBoost on this chart's values): risk {score:.2f}, alarm threshold {threshold:.2f}"


def feature_columns(frame):
    values = [c for c in frame.columns if c.split("_", 1)[0] in ("last", "min", "max", "mean")]
    return values + ["age", "sex", "cut"]


def fit(x, y):
    model = xgb.XGBClassifier(**PARAMS, scale_pos_weight=float((y == 0).sum() / max(1, (y == 1).sum())))
    return model.fit(x, y)


def v6_at(frame, scores, threshold):
    alarms = scores >= threshold
    truths = list(zip(frame.label, frame.hbo.where(frame.hbo.notna(), None), strict=True))
    return balanced_score(truths, [utility(lab, h, a) for (lab, h), a in zip(truths, alarms, strict=True)])


def records(frame, scores, threshold, mix):
    rows = frame[frame["mix"].fillna("").str.split("|").apply(lambda m: mix in m)] if mix else frame
    s = scores[rows.index]
    recs = [{"label": int(r.label), "hbo": None if pd.isna(r.hbo) else float(r.hbo), "ok": True, "alarm": bool(a)}
            for r, a in zip(rows.itertuples(), s >= threshold, strict=True)]  # fmt: skip
    out = summarize(recs)
    out["auc"] = round(roc_auc_score(rows.label, s), 4) if rows.label.nunique() == 2 else None
    return out


def with_score(prompt, score, threshold):
    """The prompt with the risk line between the task and the chart."""
    system, user = prompt[0], prompt[1]
    task, chart = user["content"].split("\n\n<chart>", 1)
    line = SCORE_LINE.format(score=score, threshold=threshold)
    return [system, {"role": "user", "content": f"{task}\n\n{line}\n\n<chart>{chart}"}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--results", required=True)
    args = ap.parse_args()
    data, model_dir, results = Path(args.data), Path(args.model_dir), Path(args.results)
    t0 = time.time()
    train = pd.read_csv(data / "tabular-A-train-all.csv")
    cols = feature_columns(train)
    medians = train[cols].median()
    x, y = train[cols].fillna(medians), train.label.to_numpy()
    oof = np.zeros(len(train))
    for fold_train, fold_test in GroupKFold(5).split(x, y, groups=train.pid):
        oof[fold_test] = fit(x.iloc[fold_train], y[fold_train]).predict_proba(x.iloc[fold_test])[:, 1]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    threshold = float(max(grid, key=lambda t: v6_at(train, oof, t)))
    model = fit(x, y)
    fit_s = round(time.time() - t0, 1)

    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(model_dir / "model.json")
    meta = {"features": cols, "medians": {c: float(v) for c, v in medians.items()}, "threshold": threshold,
            "params": PARAMS, "train_rows": len(train), "train_septic": int(y.sum()),
            "oof_auc": round(roc_auc_score(y, oof), 4), "oof_v6": round(v6_at(train, oof, threshold), 4),
            "fit_seconds": fit_s}  # fmt: skip
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

    sets = {"A-test": pd.read_csv(data / "tabular-A-test.csv"), "B": pd.read_csv(data / "tabular-B.csv")}
    scores = {name: model.predict_proba(f[cols].fillna(medians))[:, 1] for name, f in sets.items()}
    metrics = {"threshold": threshold, "oof_auc": meta["oof_auc"], "oof_v6": meta["oof_v6"], "fit_seconds": fit_s}
    for name, f in sets.items():
        for mix in ("natural", "balanced", "natural-large"):
            if f["mix"].fillna("").str.contains(mix).any():
                metrics[f"{name}/{mix}"] = records(f, scores[name], threshold, mix)
    results.mkdir(parents=True, exist_ok=True)
    (results / "xgb_metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    b = sets["B"].assign(score=scores["B"])[["pid", "cut", "label", "hbo", "mix", "score"]]
    b.to_csv(results / "scores-B.csv", index=False)

    # the prompts with the score line: OOF scores for the SFT rows (same order as tabular-A-train.csv), B as scored
    oof_by_pid = dict(zip(train.pid, oof, strict=True))
    sft_rows = pd.read_csv(data / "tabular-A-train.csv")
    fold = data / "fold"
    fold.mkdir(exist_ok=True)
    rows = [json.loads(line) for line in (data / "sft-train.jsonl").read_text(encoding="utf-8").splitlines()]
    with (
        open(fold / "sft-train.jsonl", "w", encoding="utf-8", newline="\n") as sft,
        open(fold / "grpo-prompts.jsonl", "w", encoding="utf-8", newline="\n") as grpo,
    ):
        for row, r in zip(rows, sft_rows.itertuples(), strict=True):
            prompt = with_score(row["messages"][:2], oof_by_pid[r.pid], threshold)
            sft.write(json.dumps({"messages": prompt + row["messages"][2:]}) + "\n")
            hbo = None if pd.isna(r.hbo) else float(r.hbo)
            grpo.write(json.dumps({"case_id": f"{r.pid}@h{r.cut}", "label": int(r.label), "hbo": hbo,
                                   "prompt": prompt}) + "\n")  # fmt: skip
    b_score = {f"{r.pid}@h{r.cut}": s for r, s in zip(sets["B"].itertuples(), scores["B"], strict=True)}
    rows = [json.loads(line) for line in (data / "eval-B.jsonl").read_text(encoding="utf-8").splitlines()]
    with open(fold / "eval-B.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            row["xgb"] = round(float(b_score[row["case_id"]]), 4)
            row["xgb_alarm"] = bool(row["xgb"] >= threshold)
            row["prompt"] = with_score(row["prompt"], row["xgb"], threshold)
            f.write(json.dumps(row) + "\n")
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
