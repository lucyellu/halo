"""Kaggle CPU kernel: XGBoost on 2019 hospital A-train, scored on A-test and B with reward v6 (task D, a and b).

(a) full: values (last/min/max/mean over 24 h), measurement counts (6/12/24 h), age, sex, ICU hour.
(b) shortcut probe: measurement counts only (which variables were measured and how often), no values.
The alarm threshold is the one that maximizes the v6 score on out-of-fold A-train predictions.
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

src = os.path.dirname(glob.glob("/kaggle/input/**/board.py", recursive=True)[0])
sys.path.insert(0, src)
from board import summarize  # noqa: E402
from reward import balanced_score, utility  # noqa: E402

train = pd.read_csv(f"{src}/tabular-A-train-all.csv")
tests = {"A-test": pd.read_csv(f"{src}/tabular-A-test.csv"), "B": pd.read_csv(f"{src}/tabular-B.csv")}
counts = [c for c in train.columns if c[:2] == "n6" or c[:3] in ("n12", "n24")]
values = [c for c in train.columns if c.split("_")[0] in ("last", "min", "max", "mean")]
FEATURES = {"full": counts + values + ["age", "sex", "cut"], "counts_only": counts}
PARAMS = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
              eval_metric="auc", n_jobs=4, random_state=0)


def v6(df, alarm):
    hbo = df.hbo.where(df.label == 1, None)
    truths = list(zip(df.label, hbo))
    return balanced_score(truths, [utility(l, h, a) for (l, h), a in zip(truths, alarm)])


results = {}
for name, cols in FEATURES.items():
    oof = np.zeros(len(train))
    for tr, va in GroupKFold(5).split(train, groups=train.pid):
        model = xgb.XGBClassifier(**PARAMS, scale_pos_weight=(train.label == 0).sum() / train.label.sum())
        model.fit(train.iloc[tr][cols], train.label.iloc[tr])
        oof[va] = model.predict_proba(train.iloc[va][cols])[:, 1]
    grid = np.quantile(oof, np.linspace(0.02, 0.98, 97))
    best = max(grid, key=lambda t: v6(train, oof >= t))
    model = xgb.XGBClassifier(**PARAMS, scale_pos_weight=(train.label == 0).sum() / train.label.sum())
    model.fit(train[cols], train.label)
    res = {"threshold": float(best), "train_oof_auc": round(roc_auc_score(train.label, oof), 4),
           "train_oof_score_v6": round(v6(train, oof >= best), 4)}
    for set_name, df in tests.items():
        p = model.predict_proba(df[cols])[:, 1]
        for mix in ("natural", "balanced"):
            m = df["mix"].fillna("").str.contains(mix).to_numpy()
            sub = df[m]
            recs = [{"label": int(l), "hbo": (None if np.isnan(h) else float(h)), "ok": True, "alarm": bool(a)}
                    for l, h, a in zip(sub.label, sub.hbo, p[m] >= best)]
            out = summarize(recs)
            out["auc"] = round(roc_auc_score(sub.label, p[m]), 4) if sub.label.nunique() == 2 else None
            res[f"{set_name}/{mix}"] = out
    imp = sorted(zip(cols, model.feature_importances_), key=lambda x: -x[1])[:10]
    res["top_features"] = [[c, round(float(v), 4)] for c, v in imp]
    results[name] = res
    print(name, json.dumps(res, indent=1), flush=True)
json.dump(results, open("/kaggle/working/xgb_results.json", "w"), indent=1)
