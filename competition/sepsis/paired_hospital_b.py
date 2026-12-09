"""Patient-paired analysis of the archived Hospital B replays, with no new inference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from official import read_replies
from replay import LATE_H
from sklearn.model_selection import StratifiedKFold
from stage_2019 import HERE
from units import per_patient

METRICS = ("official_utility_B_mix", "false_alarms_per_non_septic_patient_day", "alerted_by_onset_plus_3h")


def replay_decisions(hours, screener, replies_path):
    replies = read_replies(replies_path)
    keys = hours.loc[screener, "pid"] + "@h" + hours.loc[screener, "cut"].astype(str)
    if not set(keys).issubset(replies):
        raise ValueError(f"{replies_path} is missing archived screener alarms")
    keep = screener.copy()
    keep[screener] = ~np.array([(replies[key]["p_veto"] or 0.0) > 0.5 for key in keys], dtype=bool)
    return keep


def crossfit_threshold(hours, scores, screener, trained, pool, timely, seed):
    """Match the trained veto's timely-alert count or false-alarm budget on each calibration split."""
    patient = pool.index.get_indexer(hours.pid)
    if (patient < 0).any():
        raise ValueError("Archived hours include patients outside the cohort")
    septic = pool.septic.to_numpy(bool)
    best_timely_score = np.full(len(pool), -np.inf)
    eligible = timely & screener
    np.maximum.at(best_timely_score, patient[eligible], scores[eligible])
    timely_trained = np.bincount(patient[timely & trained], minlength=len(pool)) > 0
    control_alarms = screener & ~septic[patient]
    sensitivity_matched = np.zeros(len(hours), dtype=bool)
    burden_matched = np.zeros(len(hours), dtype=bool)
    fold_details = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for calibration, evaluation in splitter.split(pool, septic):
        positive = calibration[septic[calibration]]
        target = int(timely_trained[positive].sum())
        rank = len(positive) - target
        threshold = np.partition(best_timely_score[positive], rank)[rank] if target else np.nextafter(1.0, np.inf)
        if not np.isfinite(threshold):
            raise ValueError("The trained model's timely alerts exceed the screener's")
        mask = np.isin(patient, evaluation)
        sensitivity_matched[mask] = screener[mask] & (scores[mask] >= threshold)

        calibration_controls = control_alarms & ~mask
        budget = int((trained & calibration_controls).sum())
        control_scores = scores[calibration_controls]
        burden_threshold = 0.5
        if budget < len(control_scores):
            rank = len(control_scores) - budget - 1
            burden_threshold = np.nextafter(np.partition(control_scores, rank)[rank], np.inf)
        burden_matched[mask] = screener[mask] & (scores[mask] >= burden_threshold)
        fold_details.append(
            {
                "threshold": float(threshold),
                "calibration_septic": len(positive),
                "calibration_trained_timely": target,
                "calibration_threshold_timely": int((best_timely_score[positive] >= threshold).sum()),
                "burden_threshold": float(burden_threshold),
                "calibration_trained_false_alarms": budget,
                "calibration_threshold_false_alarms": int((control_scores >= burden_threshold).sum()),
                "evaluation_patients": len(evaluation),
                "evaluation_septic": int(septic[evaluation].sum()),
            }
        )
    return sensitivity_matched, burden_matched, fold_details


def patient_totals(hours, pool, decisions, timely):
    """Aggregate the same utility, alarm counts, and detection endpoints as the original replay."""
    patient = pool.index.get_indexer(hours.pid)
    order = pool.reset_index()
    metrics = []
    for pred in decisions.values():
        stats = per_patient(hours, pred, order)
        detected = np.bincount(patient[timely & pred], minlength=len(pool)) > 0
        metrics.append(np.column_stack((stats.obs - stats.hold, stats.alarm_h, detected)))
    totals = np.concatenate([stats.loc[:, ["hours"]], (stats.best - stats.hold).to_numpy()[:, None], *metrics], axis=1)
    return totals


def score_totals(controls, cases, prevalence, case_count):
    """Apply the Hospital B prevalence to the enriched replay when normalizing utility."""
    control_weight = (1 - prevalence) / prevalence * case_count[0] / case_count[1]
    return np.stack(
        (
            (cases[..., 2::3] + control_weight * controls[..., 2::3])
            / (cases[..., 1, None] + control_weight * controls[..., 1, None]),
            24 * controls[..., 3::3] / controls[..., 0, None],
            cases[..., 4::3] / case_count[0],
        ),
        axis=-1,
    )


def paired_scores(totals, septic, prevalence, draws, seed):
    cases, controls = totals[septic], totals[~septic]
    class_counts = (len(cases), len(controls))
    point = score_totals(controls.sum(axis=0), cases.sum(axis=0), prevalence, class_counts)
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, *point.shape))
    for start in range(0, draws, 128):
        stop = min(start + 128, draws)
        case_sample = cases[rng.integers(len(cases), size=(stop - start, len(cases)))].sum(axis=1)
        control_sample = controls[rng.integers(len(controls), size=(stop - start, len(controls)))].sum(axis=1)
        samples[start:stop] = score_totals(control_sample, case_sample, prevalence, class_counts)
    return point, samples


def analyze(args):
    hours = pd.read_csv(args.hours, usecols=["pid", "row", "cut", "SepsisLabel", "septic", "onset"])
    screener = pd.read_csv(args.screener, usecols=["pid", "row", "prob", "alarm"])
    hours = hours.merge(screener, on=["pid", "row"], how="outer", validate="1:1", indicator=True)
    if not hours.pop("_merge").eq("both").all():
        raise ValueError("The archived screener and evaluation hours differ")
    hours = hours.sort_values(["pid", "row"]).reset_index(drop=True)
    scores = hours.prob.to_numpy()
    screen = hours.alarm.to_numpy(bool)
    if not hours.prob.between(0, 1).all() or not np.array_equal(screen, scores >= 0.5):
        raise ValueError("The archived screener scores disagree with its 0.50 alarm threshold")

    patients = pd.read_csv(args.patients).query("set == 'B'").set_index("pid", verify_integrity=True)
    pool = hours.groupby("pid").agg(septic=("septic", "first"))
    if not pool.septic.equals(patients.septic.reindex(pool.index)):
        raise ValueError("Replay patients and label statuses must match the Hospital B index")
    septic = pool.septic.to_numpy(bool)
    if not septic.any() or septic.all():
        raise ValueError("Paired evaluation requires both septic and non-septic stays")
    prevalence = float(patients.septic.mean())
    timely = hours.cut.le(hours.onset + LATE_H).to_numpy()
    base = replay_decisions(hours, screen, args.base)
    trained = replay_decisions(hours, screen, args.trained)
    higher, burden_matched, folds = crossfit_threshold(hours, scores, screen, trained, pool, timely, args.seed)
    decisions = {
        "screener": screen,
        "base_veto": base,
        "trained_veto": trained,
        "higher_threshold": higher,
        "burden_matched_threshold": burden_matched,
    }
    totals = patient_totals(hours, pool, decisions, timely)
    point, samples = paired_scores(totals, septic, prevalence, args.draws, args.seed)

    names = list(decisions)
    deltas = {}
    for baseline in ("screener", "base_veto", "higher_threshold", "burden_matched_threshold"):
        ref, target = names.index(baseline), names.index("trained_veto")
        low, high = np.quantile(samples[:, target] - samples[:, ref], [0.025, 0.975], axis=0)
        deltas[baseline] = {
            metric: {"change": float(delta), "ci95_low": float(lo), "ci95_high": float(hi)}
            for metric, delta, lo, hi in zip(METRICS, point[target] - point[ref], low, high, strict=True)
        }
    inputs = {}
    for name in ("hours", "screener", "base", "trained", "patients"):
        with getattr(args, name).open("rb") as stream:
            inputs[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "cohort": {
            "dataset": "PhysioNet 2019 Hospital B archived replay sample",
            "unique_patients": len(pool),
            "septic_patients": int(septic.sum()),
            "non_septic_patients": int((~septic).sum()),
            "hospital_B_sepsis_prevalence": prevalence,
        },
        "input_sha256": inputs,
        "bootstrap": {"draws": args.draws, "seed": args.seed, "unit": "patient, stratified by sepsis status"},
        "higher_threshold": {"method": "five-fold cross-fitted on Hospital B", "folds": folds},
        "systems": {
            name: dict(zip(METRICS, map(float, values), strict=True))
            for name, values in zip(names, point, strict=True)
        },
        "trained_veto_minus_comparator": deltas,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=Path, default=Path("data/m-official/hours.csv"))
    parser.add_argument("--screener", type=Path, default=Path("data/m-official/signature-clean.csv"))
    parser.add_argument("--base", type=Path, default=Path("data/port-veto/eval-base/b-veto.jsonl"))
    parser.add_argument("--trained", type=Path, default=Path("data/port-veto/eval-grpo-wc3-live-r1/b-veto.jsonl"))
    parser.add_argument("--patients", type=Path, default=HERE / "data/ch2019-patients.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must be at least 2")
    result = analyze(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
