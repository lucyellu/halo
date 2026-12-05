"""Port of the 2019 Challenge winner (Morrill et al., "Can I get your Signature?") for brief N: their features, a
LightGBM regressor on the per-hour utility gain of alarming, and a threshold chosen on out-of-fold A-train utility.

`train` fits on A-train (GroupKFold OOF picks the threshold); `predict` scores the M sample's hours (features from
the full B stays) and writes one table per variant, which `official.predictions` reads as "table:<name>=<csv>".

  python competition/sepsis/signature_entry.py train --out competition/sepsis/models/signature [--no-time]
  python competition/sepsis/signature_entry.py predict --model competition/sepsis/models/signature \
      --hours data/m-official/hours.csv --table data/m-official/signature.csv
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from official import load_stays, normalized, utility_rows
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LABS = ["EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium",
        "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
        "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]  # fmt: skip
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
TIME = ["HospAdmTime", "ICULOS"]
SIGNATURE_VARS = ["BUN/CR", "PartialSOFA", "MAP", "HR", "SBP"]
LYNDON = ["1", "2", "12", "112", "122"]  # depth-3 logsignature words of a 2-channel (lead, lag) path
LGBM = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "verbose": -1}


def windows(values, row, w):
    """(n, w, c): each row's last w rows of its own stay, oldest first; NaN before the stay starts."""
    n = len(values)
    out = np.full((n, w, values.shape[1]), np.nan)
    for k in range(w):
        idx = np.flatnonzero(row >= k)
        out[idx, w - 1 - k] = values[idx - k]
    return out


def partial_sofa(f):
    """Their partial SOFA: platelets, total bilirubin, MAP < 70 and creatinine bands; a missing value scores 0."""
    plt, bil, cre = (f[c].to_numpy() for c in ("Platelets", "Bilirubin_total", "Creatinine"))
    platelets = np.where(np.isnan(plt), 0, 4 - np.digitize(plt, [20, 50, 100, 150]))
    # right-closed bands: 1.2 <= x <= 1.9, then (1.9, 5.9] ...; 1.2 itself scores 1
    bili = np.where(np.isnan(bil), 0, np.digitize(bil, [1.2 - 1e-12, 1.9, 5.9, 11.9], right=True))
    creat = np.where(np.isnan(cre), 0, np.digitize(cre, [1.2 - 1e-12, 1.9, 3.4, 4.9], right=True))
    return platelets + bili + creat + (f.MAP.to_numpy() < 70)


def logsig3(path):
    """Depth-3 logsignature of 2-channel piecewise-linear paths (n, points, 2), coefficients of LYNDON (signatory's
    "words" mode): the signature by Chen's identity, then the truncated tensor logarithm."""
    s1, s2, s3 = np.zeros((len(path), 2)), np.zeros((len(path), 2, 2)), np.zeros((len(path), 2, 2, 2))
    for e in np.diff(path, axis=1).transpose(1, 0, 2):
        e2 = np.einsum("ni,nj->nij", e, e) / 2
        s3 = (
            s3
            + np.einsum("nij,nk->nijk", s2, e)
            + np.einsum("ni,njk->nijk", s1, e2)
            + np.einsum("nij,nk->nijk", e2, e) / 3
        )
        s2 = s2 + np.einsum("ni,nj->nij", s1, e) + e2
        s1 = s1 + e
    l2 = s2 - np.einsum("ni,nj->nij", s1, s1) / 2
    l3 = (s3 - (np.einsum("ni,njk->nijk", s1, s2) + np.einsum("nij,nk->nijk", s2, s1)) / 2
          + np.einsum("ni,nj,nk->nijk", s1, s1, s1) / 3)  # fmt: skip
    return np.stack([s1[:, 0], s1[:, 1], l2[:, 0, 1], l3[:, 0, 0, 1], l3[:, 0, 1, 1]], axis=1)


def features(frame):
    """Their feature set per hourly row of stays sorted by (pid, ICULOS)."""
    row = frame.groupby("pid").cumcount().to_numpy()
    counted = LABS + ["Temp"]
    feats = {f"count8_{c}": v for c, v in zip(counted, (~np.isnan(windows(frame[counted].to_numpy(float), row, 8))).sum(1).T, strict=True)}  # fmt: skip
    f = frame[VITALS + LABS].groupby(frame.pid).ffill()
    f[STATIC] = frame[STATIC].to_numpy()
    f["ShockIndex"] = f.HR / f.SBP
    f["PartialSOFA"] = partial_sofa(f)
    f["BUN/CR"] = f.BUN / f.Creatinine
    w7 = windows(f[VITALS].to_numpy(float), row, 7)
    centered = w7 - w7.mean(axis=1, keepdims=True)  # NaN anywhere in the window -> NaN, as torch's sum gives
    for i in (2, 3):
        feats |= {f"moment{i}_{c}": v for c, v in zip(VITALS, ((centered**i).sum(1) / 6).T, strict=True)}
    w6 = windows(f[VITALS].to_numpy(float), row, 6)
    feats |= {f"max6_{c}": v for c, v in zip(VITALS, w6.max(1).T, strict=True)}
    feats |= {f"min6_{c}": v for c, v in zip(VITALS, w6.min(1).T, strict=True)}
    for c in SIGNATURE_VARS:
        w = windows(np.nan_to_num(f[[c]].to_numpy(float), nan=0.0), row, 7)[:, :, 0]  # NaN only before the stay
        rep = np.repeat(w, 2, axis=1)
        sig = np.full((len(w), len(LYNDON)), np.nan)
        full = row >= 6
        sig[full] = logsig3(np.stack([rep[full, 1:], rep[full, :-1]], axis=2))
        feats |= {f"logsig_{c}_{word}": sig[:, j] for j, word in enumerate(LYNDON)}
    return pd.concat([f.reset_index(drop=True), pd.DataFrame(feats)], axis=1)


def train(args):
    t0 = time.time()
    a_train = sorted(pd.read_csv(Path(args.data) / "tabular-A-train-all.csv").pid)
    frame = load_stays("A", a_train)
    x = features(frame)
    if args.no_time:
        x = x.drop(columns=TIME)
    if args.no_counts:
        x = x.drop(columns=[c for c in x.columns if c.startswith("count8_")])
    medians = None
    if args.impute:
        med = x.median().fillna(0.0)
        x = x.fillna(med)
        medians = {c: float(v) for c, v in med.items()}
    labels, pids = frame.SepsisLabel.to_numpy(), frame.pid.to_numpy()
    u_alarm, u_hold, best = utility_rows(labels, pids)
    y = u_alarm - u_hold  # their target: what alarming at this hour gains over holding
    oof = np.zeros(len(x))
    for fold_train, fold_test in GroupKFold(5).split(x, y, groups=pids):
        model = lgb.LGBMRegressor(**LGBM).fit(x.iloc[fold_train], y[fold_train])
        oof[fold_test] = model.predict(x.iloc[fold_test])
    grid = np.quantile(oof, np.linspace(0.30, 0.995, 140))
    curve = [normalized(u_alarm, u_hold, best, oof >= g) for g in grid]
    threshold = float(grid[int(np.argmax(curve))])
    model = lgb.LGBMRegressor(**LGBM).fit(x, y)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(out / "model.txt"))
    meta = {"features": list(x.columns), "threshold": threshold, "scale": float(oof.std()), "lgbm": LGBM,
            "no_time": args.no_time, "no_counts": args.no_counts, "impute": args.impute,
            "train_patients": len(a_train), "train_rows": len(x),
            "oof_auroc_vs_label": round(roc_auc_score(labels, oof), 4), "oof_utility": round(max(curve), 4),
            "oof_alarm_rate": round(float((oof >= threshold).mean()), 4), "seconds": round(time.time() - t0, 1)}  # fmt: skip
    if medians is not None:
        meta["medians"] = medians
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("features", "medians")}))


def predict(args):
    meta = json.loads((Path(args.model) / "meta.json").read_text(encoding="utf-8"))
    model = lgb.Booster(model_file=str(Path(args.model) / "model.txt"))
    hours = pd.read_csv(args.hours)
    frame = load_stays("B", set(hours.pid))
    frame["row"] = frame.groupby("pid").cumcount()
    x = features(frame)[meta["features"]]
    if meta.get("medians"):
        x = x.fillna(pd.Series(meta["medians"]))
    frame["gain"] = model.predict(x)
    gain = hours[["pid", "row"]].merge(frame[["pid", "row", "gain"]], on=["pid", "row"], how="left").gain.to_numpy()
    if np.isnan(gain).any():
        raise ValueError(f"{int(np.isnan(gain).sum())} M hours have no B stay row")
    # a probability for the scorer's AUROC, consistent with the decision: >= 0.5 exactly when gain >= threshold
    prob = 1 / (1 + np.exp(-(gain - meta["threshold"]) / meta["scale"]))
    table = hours[["pid", "row"]].assign(prob=prob, alarm=gain >= meta["threshold"])
    table.to_csv(args.table, index=False)
    print(json.dumps({"rows": len(table), "alarm_rate": round(float(table.alarm.mean()), 4)}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--out", required=True)
    tr.add_argument("--data", default="data/f-fold", help="holds tabular-A-train-all.csv (the A-train patients)")
    tr.add_argument("--no-time", action="store_true", help="drop ICULOS and HospAdmTime, as L's XGBoost does")
    tr.add_argument("--no-counts", action="store_true", help="drop 8 h lab/Temp measurement-count features")
    tr.add_argument("--impute", action="store_true", help="fill NaNs with A-train medians so LightGBM cannot split on missingness")
    pr = sub.add_parser("predict")
    pr.add_argument("--model", required=True)
    pr.add_argument("--hours", required=True)
    pr.add_argument("--table", required=True)
    args = ap.parse_args()
    {"train": train, "predict": predict}[args.cmd](args)


if __name__ == "__main__":
    main()
