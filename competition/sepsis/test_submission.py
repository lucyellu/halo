"""Automated CPU verification suite for the Halo ft-gpt-oss sepsis veto submission.

Checks every non-GPU failure mode before submission:
  1. Zero Hospital A (train) / Hospital B (eval) patient overlap (and local JSONL leakage check when present)
  2. Shortcut-free screener features (no ICULOS, HospAdmTime, or count8_* columns) & bit-identical NumPy LightGBM
  3. Reward v6 parser and clinical timing score logic
  4. End-to-end judge_eval.py dry-run (pure-NumPy screener, official scorer, [RUNTIME] budget output)
  5. Manifest schema, base_commit ancestry, artifact presence, file size (<10 MB), and secret hygiene

Run:
  pytest -v competition/sepsis/test_submission.py
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

SEPSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SEPSIS_DIR.parents[1]
sys.path.insert(0, str(SEPSIS_DIR))

from lgbm_numpy import predict as lgbm_numpy_predict  # noqa: E402
from reward import FALSE_ALARM, HOLD, MISS, TP_MAX, parse, utility  # noqa: E402


def test_zero_hospital_a_b_patient_overlap():
    """Hospital A (training) and Hospital B (evaluation) patient IDs must be strictly disjoint."""
    patients = pd.read_csv(SEPSIS_DIR / "data" / "ch2019-patients.csv")
    a_pids = set(patients.loc[patients.set == "A", "pid"])
    b_pids = set(patients.loc[patients.set == "B", "pid"])
    assert len(a_pids) > 15000
    assert len(b_pids) == 20000
    assert a_pids.isdisjoint(b_pids)

    # Verify setB parquet only contains Hospital B patients
    b_frame = pd.read_parquet(SEPSIS_DIR / "data" / "ch2019-setB.parquet", columns=["pid"])
    parquet_pids = set(b_frame["pid"].unique())
    assert parquet_pids.issubset(b_pids)
    assert parquet_pids.isdisjoint(a_pids)


def test_local_training_jsonls_have_zero_hospital_b_leakage():
    """If local port-veto JSONLs exist, verify zero Hospital B patients appear in any training/val split."""
    data_dir = REPO_ROOT / "data" / "port-veto"
    if not data_dir.exists():
        pytest.skip("Local data/port-veto not staged on this machine")
    patients = pd.read_csv(SEPSIS_DIR / "data" / "ch2019-patients.csv")
    b_pids = set(patients.loc[patients.set == "B", "pid"])
    a_pids = set(patients.loc[patients.set == "A", "pid"])

    grpo_p = data_dir / "grpo-prompts.jsonl"
    if grpo_p.exists():
        pids = set()
        with open(grpo_p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    pids.add(json.loads(line)["case_id"].split("@", 1)[0])
        assert len(pids) > 5000
        assert pids.isdisjoint(b_pids), f"Hospital B leakage in grpo-prompts: {pids & b_pids}"
        assert pids.issubset(a_pids)

    stats_p = REPO_ROOT / "competition" / "results" / "port-veto" / "data-stats.json"
    if stats_p.exists():
        st = json.loads(stats_p.read_text(encoding="utf-8"))
        assert st.get("overlap_train_val_patients", 0) == 0
        assert st.get("overlap_train_B_patients", 0) == 0


def test_screener_is_shortcut_free_and_numpy_matches_lightgbm():
    """Pinned signature-clean screener must exclude time/count shortcuts and match LightGBM bit-for-bit."""
    model_dir = SEPSIS_DIR / "models" / "signature-clean"
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    feats = meta["features"]

    # No time-in-ICU or lab-ordering-count shortcuts
    forbidden = {"ICULOS", "HospAdmTime"}
    assert not (forbidden & set(feats)), f"Time shortcuts found: {forbidden & set(feats)}"
    assert not [f for f in feats if f.startswith("count8_")], "Measurement count shortcuts found"
    assert meta.get("medians"), "Median imputation dict required to eliminate missingness splits"

    # Bit-identical parity between pure-NumPy evaluator and lightgbm.Booster on real Hospital B rows
    lgb = pytest.importorskip("lightgbm")
    from judge_eval import sig_features  # noqa: PLC0415

    b_frame = pd.read_parquet(SEPSIS_DIR / "data" / "ch2019-setB.parquet")
    sample_pids = sorted(b_frame["pid"].unique())[:15]
    sub = b_frame[b_frame["pid"].isin(sample_pids)].sort_values(["pid", "ICULOS"]).reset_index(drop=True)
    x = sig_features(sub)[feats].fillna(pd.Series(meta["medians"]))
    assert not x.isna().any().any(), "NaNs remain after median imputation"

    x_np = x.to_numpy(dtype=float)
    pred_np = lgbm_numpy_predict(model_dir / "model.txt", x_np)
    booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
    pred_lgb = booster.predict(x_np)
    max_diff = float(np.max(np.abs(pred_np - pred_lgb)))
    assert max_diff < 1e-12, f"lgbm_numpy diverged from lightgbm.Booster: max_diff={max_diff}"


def test_reward_parser_and_v6_math():
    """Verify JSON parser decisions, fail-safe handling, and reward v6 clinical window values."""
    ok, alarm, _, _ = parse('{"decision": "alarm", "reason": "Lactate 3.4, HR 118."}')
    assert ok and alarm

    ok, alarm, _, _ = parse('{"decision": "hold", "reason": "MAP 84, WBC 8.2, stable."}')
    assert ok and not alarm

    ok, alarm, _, _ = parse("not valid json at all")
    assert not ok and not alarm

    # Reward v6 clinical timing checks
    assert utility(1, 6.0, True) == pytest.approx(TP_MAX)
    assert utility(1, 0.0, True) == pytest.approx(TP_MAX)
    assert utility(1, 6.0, False) == pytest.approx(MISS)
    assert utility(0, 0.0, False) == pytest.approx(HOLD)
    assert utility(0, 0.0, True) == pytest.approx(FALSE_ALARM)
    # Premature alarm (>12h before onset) scored as false alarm
    assert utility(1, 20.0, True) == pytest.approx(FALSE_ALARM)
    assert utility(1, 20.0, False) == pytest.approx(HOLD)


def test_judge_eval_dry_run_and_runtime_budget(tmp_path):
    """Run judge_eval.py --dry-run-screener end-to-end and verify [RUNTIME] budget output."""
    out_dir = tmp_path / "judge-dry"
    res = subprocess.run(
        [
            sys.executable,
            str(SEPSIS_DIR / "judge_eval.py"),
            "--model",
            "dry-run-check",
            "--seed",
            "0",
            "--n-patients",
            "150",
            "--dry-run-screener",
            "--out",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"judge_eval failed:\n{res.stderr}"
    assert "[RUNTIME] setup+screener:" in res.stdout
    assert "-> OK]" in res.stdout
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_patients"] == 150
    assert summary["screener_seconds"] < 1800
    assert "official_utility" in summary["screener_alone"]


def test_judge_charts_match_source_without_object_arrays():
    """The portable evaluation data must keep the original chart values and missingness."""
    data = SEPSIS_DIR / "data"
    source = pd.read_parquet(data / "ch2019-setB.parquet").sort_values(["pid", "ICULOS"])
    with np.load(data / "ch2019-setB.npz", allow_pickle=False) as chart:
        assert set(chart.files) == set(source.columns) - {"set"}
        for name in chart.files:
            np.testing.assert_array_equal(chart[name], source[name].to_numpy())


def test_recorded_bundle_matches_reported_headline(tmp_path):
    """Verify the offline command follows the saved runs and White Circle verdicts."""
    out = tmp_path / "recorded"
    subprocess.run(
        [sys.executable, str(SEPSIS_DIR / "reproduce.py"), "recorded", "--out", str(out)],
        check=True,
    )
    report = json.loads((out / "results.json").read_text(encoding="utf-8"))
    headline = report["recorded"]["headline"]
    assert headline["utility_mean"] == {"screener": 0.0867, "base": 0.0866, "trained": 0.1129}
    assert headline["utility_gain_pct"] == 30.3
    assert headline["false_alarm_reduction_pct"] == 23.6
    assert headline["trained_veto_precision_pct"] == 97.0
    assert headline["alerted_by_onset_plus_3h_pct"] == {"screener": 80.4, "base": 80.0, "trained": 79.4}
    assert report["whitecircle_reward_replay"][0]["rewards"] == [-1.0, 0.7, 0.7, 1.0, -1.0, -1.0, 0.7, 1.0]


def test_threshold_matching_uses_only_the_calibration_patients():
    from paired_hospital_b import crossfit_threshold
    from sklearn.model_selection import StratifiedKFold

    pool = pd.DataFrame({"septic": [1] * 10 + [0] * 10}, index=[f"p{i:02d}" for i in range(20)])
    hours = pd.DataFrame({"pid": pool.index})
    scores = np.tile(np.linspace(0.51, 0.99, 10), 2)
    screener = np.ones(len(hours), dtype=bool)
    trained = scores > 0.74
    septic = pool.septic.to_numpy(bool)
    seed = 42
    _, evaluation = next(StratifiedKFold(5, shuffle=True, random_state=seed).split(pool, septic))

    timely, burden, folds = crossfit_threshold(hours, scores, screener, trained, pool, septic, seed)
    changed = trained.copy()
    changed[evaluation] = ~changed[evaluation]
    new_timely, new_burden, new_folds = crossfit_threshold(hours, scores, screener, changed, pool, septic, seed)

    assert folds[0] == new_folds[0]
    np.testing.assert_array_equal(timely[evaluation], new_timely[evaluation])
    np.testing.assert_array_equal(burden[evaluation], new_burden[evaluation])
    assert folds[1:] != new_folds[1:]
    for fold in folds:
        assert fold["calibration_threshold_timely"] == fold["calibration_trained_timely"]
        assert fold["calibration_threshold_false_alarms"] == fold["calibration_trained_false_alarms"]


def test_paired_replay_matches_the_historical_hospital_b_scores(tmp_path):
    for rel in (
        "data/m-official/hours.csv",
        "data/m-official/signature-clean.csv",
        "data/port-veto/eval-base/b-veto.jsonl",
        "data/port-veto/eval-grpo-wc3-live-r1/b-veto.jsonl",
    ):
        if not (REPO_ROOT / rel).exists():
            pytest.skip("The historical replay archive is needed for exact regeneration")

    out = tmp_path / "paired.json"
    subprocess.run(
        [sys.executable, str(SEPSIS_DIR / "paired_hospital_b.py"), "--out", str(out)],
        cwd=REPO_ROOT,
        check=True,
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    archived = json.loads((REPO_ROOT / "competition/reproduction/paired-hospital-b.json").read_text(encoding="utf-8"))
    assert report["input_sha256"] == archived["input_sha256"]
    assert report["cohort"]["unique_patients"] == 3142
    historical_json = REPO_ROOT / "competition/results/port-veto/score-wc3-live.json"
    historical = json.loads(historical_json.read_text(encoding="utf-8"))["full_B_sample"]
    for name, previous in (("screener", "screener_alone"), ("base_veto", "base"), ("trained_veto", "grpo_wc3_live_r1")):
        metrics, expected = report["systems"][name], historical[previous]
        assert round(metrics["official_utility_B_mix"], 4) == expected["utility_B_mix"]
        assert round(metrics["false_alarms_per_non_septic_patient_day"], 3) == expected["false_alarms_per_patient_day"]
        assert round(metrics["alerted_by_onset_plus_3h"], 4) == expected["any_alarm_by_onset+3"]
    for name, deltas in report["trained_veto_minus_comparator"].items():
        for metric, interval in deltas.items():
            assert interval == pytest.approx(archived["trained_veto_minus_comparator"][name][metric], abs=1e-12)


def test_submission_manifest_and_repo_hygiene():
    """Verify submission.yaml schema/types, base_commit ancestry, SUBMISSION.md, artifacts, size, and secrets."""
    sub_yaml = REPO_ROOT / "competition" / "submission.yaml"
    mine = yaml.safe_load(sub_yaml.read_text(encoding="utf-8"))
    ref_txt = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", "halo/competition:competition/submission.yaml"],
        text=True,
    )
    ref = yaml.safe_load(ref_txt)

    assert set(mine.keys()) == set(ref.keys()), f"Key mismatch: {set(mine.keys()) ^ set(ref.keys())}"
    assert mine["track"] == "ft-gpt-oss"
    assert isinstance(mine["result"]["baseline"], (int, float))
    assert isinstance(mine["result"]["value"], (int, float))
    assert isinstance(mine["result"]["repeats"], int) and mine["result"]["repeats"] >= 3
    assert isinstance(mine["extra"]["model"], str) and mine["extra"]["model"] == "unsloth/gpt-oss-20b-BF16"

    # base_commit must be a 40-char hex ancestor of HEAD and halo/competition
    bc = mine["base_commit"]
    assert re.fullmatch(r"[0-9a-f]{40}", bc)
    assert subprocess.run(["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", bc, "HEAD"]).returncode == 0

    # All listed artifacts exist
    for art in mine.get("artifacts", []):
        assert (REPO_ROOT / art).exists(), f"Missing artifact: {art}"

    # SUBMISSION.md checks
    sub_md = (REPO_ROOT / "competition" / "SUBMISSION.md").read_text(encoding="utf-8")
    assert len(sub_md.splitlines()) <= 65
    assert "Rules read and accepted by:" in sub_md
    assert "`work`" in sub_md

    # No tracked changed file > 10 MB and zero secret patterns
    changed = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "--name-only", f"{bc}..HEAD"],
        text=True,
    ).splitlines()
    secret_re = re.compile(
        r"(hf_[A-Za-z0-9]{20,}|wc-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY)"
    )
    for rel in changed:
        assert not rel.startswith("logs/") and rel != "state.md" and not rel.endswith(".env"), f"Forbidden path: {rel}"
        p = REPO_ROOT / rel
        if not p.exists():
            continue
        assert p.stat().st_size <= 10 * 1024 * 1024, f"File > 10 MB: {rel}"
        if p.suffix in {".py", ".md", ".yaml", ".yml", ".json", ".html", ".txt", ".sh"} and p.stat().st_size < 2_000_000:
            assert not secret_re.search(p.read_text(encoding="utf-8", errors="ignore")), f"Secret pattern in {rel}"

    # Single-node rerun safety: run.command must not invoke modal or require API keys, and Halo recipes must parse
    run_cmd = mine["run"]["command"]
    assert "modal " not in run_cmd, f"run.command must run on single-node Halo image without modal: {run_cmd}"
    assert "/tmp/" in run_cmd, f"run.command must write outputs outside repo tree (/tmp/): {run_cmd}"
    assert mine["run"]["minutes"] <= 30, f"run.minutes exceeds 30-min rerun budget: {mine['run']['minutes']}"
    recipe_path = REPO_ROOT / mine["finetune"]["recipe"]
    assert recipe_path.exists(), f"Missing standalone Halo recipe: {recipe_path}"
    recipe_cfg = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    assert recipe_cfg.get("report_to") == "none"
    sft_cfg_path = REPO_ROOT / "competition" / "sepsis" / "configs" / "sft-live-gpt-oss-20b.yaml"
    assert sft_cfg_path.exists() and yaml.safe_load(sft_cfg_path.read_text(encoding="utf-8")).get("report_to") == "none"


def test_openai_completions_veto_and_multiturn_template_parity():
    """Verify VLLM_SERVER_URL (/v1/completions) uses exact gpt-oss-multiturn non-thinking template + PREFIX + logprobs."""
    import http.server  # noqa: PLC0415
    import threading  # noqa: PLC0415

    from judge_eval import PREFIX, render_prompt_text, run_openai_veto  # noqa: PLC0415

    tmpl_path = REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-multiturn.jinja"
    msgs = [
        {"role": "system", "content": "SYS_TEXT"},
        {"role": "user", "content": "USER_TEXT"},
    ]
    rendered = render_prompt_text(msgs, tmpl_path)
    expected = (
        "<|start|>system<|message|>SYS_TEXT<|end|>"
        "<|start|>user<|message|>USER_TEXT<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|><|end|>"
        "<|start|>assistant<|channel|>final<|message|>"
    )
    assert rendered == expected

    received_bodies = []

    class MockVLLMHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_bodies.append((self.path, body))
            resp = {
                "choices": [
                    {
                        "text": 'hold", "reason": "MAP 82 mmHg and HR 76 show stable perfusion."}<|return|>',
                        "logprobs": {"top_logprobs": [{"hold": -0.05, "alarm": -3.10}]},
                    }
                ]
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockVLLMHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        prompts = [{"case_id": "B001@h12", "prompt": msgs}]
        out = run_openai_veto(f"http://127.0.0.1:{port}/v1", "served-gpt-oss", prompts, tmpl_path, 96, 0, workers=2)
        assert len(received_bodies) == 1
        path, body = received_bodies[0]
        assert path == "/v1/completions"
        assert body["prompt"] == expected + PREFIX
        rec = out["B001@h12"]
        assert rec["ok"] is True
        assert rec["alarm"] is False
        assert rec["p_veto"] > 0.94
    finally:
        srv.shutdown()
