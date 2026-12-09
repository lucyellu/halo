"""Audit the saved sepsis results or rerun the pinned three-seed evaluation."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path

from reward import combine_whitecircle_reward

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BUNDLE = REPO / "competition" / "reproduction"
PIPELINES = {"screener": "screener_alone", "base": "veto_pipeline", "trained": "veto_pipeline"}
METRICS = (
    "official_utility",
    "false_alarms_per_patient_day",
    "alerts_per_nurse_per_shift",
    "sirs_lookalike_fa_per_patient_day",
    "sensitivity",
    "any_alarm_by_onset+3",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_inputs(config):
    for relative_path, expected in config["sha256"].items():
        path = REPO / relative_path
        content = path.read_bytes()
        if path.suffix not in {".npz", ".parquet"}:
            content = content.replace(b"\r\n", b"\n")
        actual = hashlib.sha256(content).hexdigest()
        if actual != expected:
            raise ValueError(f"{relative_path}: expected SHA-256 {expected}, got {actual}")


def verify_cohort(summary, config, seed):
    expected = config["evaluation"]["cohort_sha256"][str(seed)]
    if summary["cohort_sha256"] != expected:
        raise ValueError(f"Seed {seed}: unexpected Hospital B cohort {summary['cohort_sha256']}")


def collect_runs(runs):
    rows = {}
    for seed, pair in runs.items():
        screener = pair["base"]["screener_alone"]
        if screener != pair["trained"]["screener_alone"]:
            raise ValueError(f"Seed {seed}: screener scores differ between model runs")
        rows[str(seed)] = {
            "alarm_hours": pair["base"]["alarm_hours"],
            "total_seconds": {role: summary["total_seconds"] for role, summary in pair.items()},
            **{role: pair[role if role != "screener" else "base"][key] for role, key in PIPELINES.items()},
        }

    aggregates = {}
    for role in PIPELINES:
        values = [row[role] for row in rows.values()]
        means = {metric: statistics.mean(value[metric] for value in values) for metric in METRICS}
        utility = [value["official_utility"] for value in values]
        aggregates[role] = means | {"utility_sample_sd": statistics.stdev(utility) if len(utility) > 1 else None}
        if role != "screener":
            vetoes = sum(value["vetoes"] for value in values)
            right = sum(value["vetoes_right"] for value in values)
            aggregates[role].update(vetoes=vetoes, vetoes_right=right, vetoes_wrong=vetoes - right,
                                    pooled_veto_precision=right / vetoes if vetoes else None)

    base, trained = (aggregates[role] for role in ("base", "trained"))
    gain = trained["official_utility"] - base["official_utility"]
    false_alarms = "false_alarms_per_patient_day"
    false_alarm_cut = 100 * (1 - trained[false_alarms] / base[false_alarms]) if base[false_alarms] else None
    utility_gain_pct = 100 * gain / base["official_utility"] if base["official_utility"] else None
    precision = trained["pooled_veto_precision"]
    return {
        "seeds": rows,
        "mean": aggregates,
        "trained_vs_base": {
            "utility_gain": gain,
            "utility_gain_pct": utility_gain_pct,
            "false_alarm_reduction_pct": false_alarm_cut,
        },
        "headline": {
            "utility_mean": {role: round(metrics["official_utility"], 4) for role, metrics in aggregates.items()},
            "utility_gain_pct": round(utility_gain_pct, 1) if utility_gain_pct is not None else None,
            "false_alarms_per_patient_day": {role: round(metrics[false_alarms], 2) for role, metrics in aggregates.items()},
            "false_alarm_reduction_pct": round(false_alarm_cut, 1) if false_alarm_cut is not None else None,
            "trained_veto_precision_pct": round(100 * precision, 1) if precision is not None else None,
            "alerted_by_onset_plus_3h_pct": {
                role: round(100 * metrics["any_alarm_by_onset+3"], 1) for role, metrics in aggregates.items()
            },
        },
    }


def load_recorded_runs(manifest, seeds):
    return {
        seed: {role: load_json(REPO / path) for role, path in manifest["headline"]["seeds"][str(seed)].items()}
        for seed in seeds
    }


def replay_whitecircle():
    fixture = load_json(BUNDLE / "whitecircle_example.json")
    outputs = []
    for group in fixture["groups"]:
        rewards = []
        for clinical, verdict in zip(group["v6_rewards"], group["wc"], strict=True):
            policies = verdict["policies"]
            if verdict["scored"] and policies:
                score = 1 - sum(policies.values()) / len(policies)
                if score != verdict["score"] or any(policies.values()) != verdict["flagged"]:
                    raise ValueError("Saved policy outcomes do not agree with their score")
            rewards.append(combine_whitecircle_reward(clinical, verdict, fixture["wc_weight"]))
        if rewards != group["rewards"]:
            raise ValueError("Offline White Circle reward replay differs from the saved group")
        outputs.append({"case_id": group["case_id"], "rewards": rewards, "kept_for_grpo": len(set(rewards)) > 1})
    return outputs


def verify_table_sources(manifest):
    for table in manifest["tables"].values():
        for row in table["rows"].values():
            for source in row:
                filename, _, pointer = source.partition("#")
                path = REPO / filename
                if not path.is_file():
                    raise ValueError(f"Missing results source {filename}")
                if pointer and path.suffix == ".json":
                    value = load_json(path)
                    for key in pointer.split("/")[1:]:
                        value = value[int(key)] if isinstance(value, list) else value[key]


def run_judge(out, config, seed, role):
    evaluation = config["evaluation"]
    command = [
        sys.executable, str(HERE / "judge_eval.py"), "--seed", str(seed), "--unit", evaluation["unit"],
        "--n-patients", str(evaluation["patients"]), "--max-tokens", str(evaluation["max_tokens"]),
        "--tau", str(evaluation["veto_threshold"]), "--backend", "vllm", "--out", str(out),
    ]
    if role == "screener":
        command.extend(["--model", role, "--dry-run-screener"])
    else:
        model = config["models"][role]
        command.extend(["--model", model["repo_id"], "--revision", model["revision"]])
    out.mkdir(parents=True)
    with (out / "run.log").open("w", encoding="utf-8") as log:
        print(json.dumps(command), file=log, flush=True)
        print(f"Running {role}, seed {seed}. Log: {out / 'run.log'}", flush=True)
        subprocess.run(
            command, cwd=REPO, check=True, stdout=log, stderr=subprocess.STDOUT,
            env=os.environ | {"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"},
        )
    summary = load_json(out / "summary.json")
    verify_cohort(summary, config, seed)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("recorded", "screener", "gpu", "whitecircle"))
    parser.add_argument("--out", type=Path, required=True, help="new output directory outside the checkout")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), help="run a single seed in gpu mode")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(REPO) or out.exists():
        parser.error("--out must be a new directory outside the checkout")
    if args.seed is not None and args.mode != "gpu":
        parser.error("--seed is only available in gpu mode")

    config = load_json(BUNDLE / "inputs.json")
    verify_inputs(config)
    manifest = load_json(BUNDLE / "results.json")
    seeds = config["evaluation"]["seeds"] if args.seed is None else [args.seed]
    checkout_commit = None
    if git := shutil.which("git"):
        revision = subprocess.run(
            [git, "-c", f"safe.directory={REPO}", "rev-parse", "HEAD"],
            cwd=REPO, capture_output=True, text=True, check=False,
        )
        if revision.returncode == 0:
            checkout_commit = revision.stdout.strip()
    report = {
        "mode": args.mode,
        "checkout_commit": checkout_commit,
        "inputs": config,
        "python": platform.python_version(),
        "packages": dict(sorted((dist.metadata["Name"], dist.version) for dist in distributions())),
    }
    out.mkdir(parents=True)
    if args.mode in ("recorded", "whitecircle"):
        report["whitecircle_reward_replay"] = replay_whitecircle()
    if args.mode == "recorded":
        verify_table_sources(manifest)
    if args.mode != "whitecircle":
        recorded = load_recorded_runs(manifest, seeds)
        report["recorded"] = collect_runs(recorded)
        if args.mode == "screener":
            report["screener_rerun"] = {}
            for seed in seeds:
                fresh = run_judge(out / f"screener-s{seed}", config, seed, "screener")
                if fresh["screener_alone"] != recorded[seed]["base"]["screener_alone"]:
                    raise ValueError(f"Seed {seed}: screener metrics differ from the historical result")
                report["screener_rerun"][str(seed)] = fresh
        if args.mode == "gpu":
            runs = {}
            for seed in seeds:
                pair = {role: run_judge(out / f"{role}-s{seed}", config, seed, role) for role in ("base", "trained")}
                if pair["base"]["screener_alone"] != recorded[seed]["base"]["screener_alone"]:
                    raise ValueError(f"Seed {seed}: screener metrics differ from the historical result")
                runs[seed] = pair
            report["rerun"] = collect_runs(runs)
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Completed {args.mode}. Results: {out / 'results.json'}")


if __name__ == "__main__":
    main()
