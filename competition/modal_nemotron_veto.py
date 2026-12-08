"""Second Primary Track (`ft-nemotron`) Modal pipeline: NVIDIA Nemotron 3.5 Lightning (30B-A3B hybrid Mamba-2 + MoE).

Reuses the exact Hospital A shortcut-free veto training split (`/mnt/halo/port-veto/data/{sft-train-bal,sft-val,grpo-prompts}.jsonl`,
zero Hospital B patient overlap) and cached `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` weights on Modal Volume `halo-runs`:
  1. In parallel at t=0:
     - Base 3-seed `judge_eval.py` (seeds 0, 1, 2 x 3,000 fresh Hospital B patients on H200) + 200-item `general_check.py`
     - Stage-1 Halo 1.3.0 Attention+Mamba LoRA SFT (`q/k/v/o_proj`, `in_proj`, `out_proj` on 1x B200) + streaming CPU merge
  2. Stage-2 vLLM rollout (H200, `--trust-remote-code`, `mamba_ssm_cache_dtype="float32"`, `enable_thinking=False`)
     -> 3-Policy White Circle clinical safety scoring (`score_wc_groups.py`, 240 groups = 1,920 checks)
     -> Halo 1.3.0 Offline DAPO GRPO (1x B200) + streaming CPU merge
  3. In parallel:
     - Trained 3-seed `judge_eval.py` (seeds 0, 1, 2 x 3,000 fresh Hospital B patients on H200) + 200-item `general_check.py`
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

ROOT = Path("/mnt/halo")
EXP = "nemotron-veto"
DATA_DIR = ROOT / "port-veto" / "data"
BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"]

HF_ENV = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HF_HUB_ETAG_TIMEOUT": "60",
    "HF_HUB_DOWNLOAD_TIMEOUT": "120",
    "TQDM_DISABLE": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
}

SFT_RECIPE = {
    "conversation_field": "messages",
    "test_size": None,
    "use_peft": True,
    "lora_r": 32,
    "lora_alpha": 64,
    "moe_balancing": "none",
    "pad_token": "<unk>",
    "assistant_message_template": "<|im_start|>assistant\n",
    "packing": True,
    "max_length": 4096,
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True,
    "max_steps": 250,
    "learning_rate": 5.0e-5,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 15,
    "save_strategy": "steps",
    "save_steps": 50,
    "save_total_limit": None,
    "save_only_model": True,
    "eval_strategy": "steps",
    "eval_steps": 50,
    "logging_steps": 10,
    "logging_first_step": True,
    "report_to": "none",
    "remove_unused_columns": False,
    "seed": 0,
}

GRPO_RECIPE = {
    "use_peft": True,
    "lora_r": 32,
    "lora_alpha": 64,
    "moe_balancing": "none",
    "pad_token": "<unk>",
    "loss_type": "dapo",
    "advantage_method": "z_norm",
    "kl_beta": 0.06,
    "min_log_prob": -1.0,
    "drop_degenerate_groups": True,
    "use_chunked_grpo_logprobs": True,
    "max_prompt_length": 6144,
    "max_completion_length": 256,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 16,
    "gradient_checkpointing": True,
    "num_train_epochs": 1.0,
    "learning_rate": 3.0e-6,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 5,
    "save_strategy": "steps",
    "save_steps": 50,
    "save_only_model": True,
    "logging_steps": 5,
    "logging_first_step": True,
    "report_to": "none",
    "remove_unused_columns": False,
    "seed": 1,
}

app = modal.App("halo-nemotron-veto")
repo = Path(__file__).resolve().parents[1]
sepsis = Path(__file__).resolve().parent / "sepsis"

blackwell_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        HF_ENV
        | {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(sepsis / "score_wc_groups.py", "/opt/sepsis/score_wc_groups.py")
    .add_local_file(sepsis / "whitecircle_policies.json", "/opt/sepsis/whitecircle_policies.json")
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "ln -sf $(command -v python3) /usr/local/bin/python",
        "python -m pip install -q 'modal==1.7.0' pandas pyarrow certifi && python -c 'import vllm, grpclib; print(vllm.__version__)'",
    )
    .env({k: v for k, v in HF_ENV.items() if k != "TQDM_DISABLE"} | {"VLLM_SERVER_DEV_MODE": "0"})
    .add_local_file(sepsis / "reward.py", "/opt/sepsis/reward.py")
    .add_local_file(sepsis / "board.py", "/opt/sepsis/board.py")
    .add_local_file(sepsis / "eval_vllm.py", "/opt/sepsis/eval_vllm.py")
    .add_local_file(sepsis / "rollout_port_veto.py", "/opt/sepsis/rollout_port_veto.py")
    .add_local_file(sepsis / "lgbm_numpy.py", "/workspace/competition/sepsis/lgbm_numpy.py")
    .add_local_file(sepsis / "reward.py", "/workspace/competition/sepsis/reward.py")
    .add_local_file(sepsis / "evaluate_sepsis_score.py", "/workspace/competition/sepsis/evaluate_sepsis_score.py")
    .add_local_file(sepsis / "judge_eval.py", "/workspace/competition/sepsis/judge_eval.py")
    .add_local_file(sepsis / "data" / "ch2019-patients.csv", "/workspace/competition/sepsis/data/ch2019-patients.csv")
    .add_local_file(sepsis / "data" / "ch2019-setB.npz", "/workspace/competition/sepsis/data/ch2019-setB.npz")
    .add_local_file(sepsis / "models" / "signature-clean" / "model.txt", "/workspace/competition/sepsis/models/signature-clean/model.txt")
    .add_local_file(sepsis / "models" / "signature-clean" / "meta.json", "/workspace/competition/sepsis/models/signature-clean/meta.json")
    .add_local_file(repo / "eval" / "general_check.py", "/opt/eval/general_check.py")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
VOL = {"/mnt/halo": volume}


def tail(path: Path, n: int = 35) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:] if path.exists() else []


def run(cmd: list[str], log: Path, deadline_s: float, cwd: str = "/workspace") -> tuple:
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"$ {' '.join(map(str, cmd))}\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd)
        try:
            rc = proc.wait(timeout=deadline_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            rc = "timeout"
    return rc, round(time.time() - t0, 1)


def find_adapters(out_dir: Path) -> dict[int, str]:
    found = {int(p.parent.name[11:]): str(p.parent) for p in out_dir.glob("checkpoint-*/adapter_model.safetensors")}
    if (out_dir / "adapter_model.safetensors").exists():
        found[-1] = str(out_dir)
    return found


def eval_losses(text: str, eval_steps: int) -> list[tuple[int, float]]:
    return [(eval_steps * (i + 1), float(x)) for i, x in enumerate(re.findall(r"'eval_loss': '?([\d.]+)", text))]


def run_until_plateau(cmd: list[str], log: Path, deadline_s: float, patience: int, eval_steps: int) -> tuple:
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"$ {' '.join(map(str, cmd))}\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd="/workspace")
        rc = None
        while rc is None:
            try:
                rc = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                if time.time() - t0 > deadline_s:
                    proc.kill()
                    proc.wait()
                    rc = "timeout"
                    break
                text = log.read_text(encoding="utf-8", errors="replace")
                losses = [x for _, x in eval_losses(text, eval_steps)]
                if len(losses) > patience and min(losses[-patience:]) >= min(losses[:-patience]):
                    time.sleep(20)
                    proc.kill()
                    proc.wait()
                    rc = "early_stop"
    return rc, round(time.time() - t0, 1)


@app.function(image=blackwell_image, gpu="B200", cpu=4, memory=98304, volumes=VOL, timeout=75 * 60)
def sft_train_nemotron(
    variant: str = "sft-bal",
    max_steps: int = 250,
    lr: float = 5.0e-5,
    patience: int = 3,
) -> dict:
    import yaml  # noqa: PLC0415
    from datasets import DatasetDict, load_dataset  # noqa: PLC0415

    work = ROOT / EXP / variant
    out_dir = work / "ckpt"
    dd_dir = ROOT / EXP / "data-bal-dd"
    if not dd_dir.exists():
        dd_dir.parent.mkdir(parents=True, exist_ok=True)
        files = {"train": str(DATA_DIR / "sft-train-bal.jsonl"), "test": str(DATA_DIR / "sft-val.jsonl")}
        DatasetDict(load_dataset("json", data_files=files)).save_to_disk(str(dd_dir))

    recipe = SFT_RECIPE | {"max_steps": max_steps, "learning_rate": lr}
    config = {
        "model_name_or_path": BASE_MODEL,
        "dataset": [str(dd_dir)],
        **recipe,
        "lora_target_modules": LORA_TARGETS,
        "output_dir": str(out_dir),
    }
    work.mkdir(parents=True, exist_ok=True)
    (work / "sft.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    log = work / "train.log"
    rc, secs = run_until_plateau(
        ["python", "scripts/training/sft.py", str(work / "sft.yaml")],
        log,
        65 * 60,
        patience,
        recipe["eval_steps"],
    )
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    losses = [float(x) for x in re.findall(r"'loss': '?([\d.]+)", text)]
    evals = eval_losses(text, recipe["eval_steps"])
    saved = find_adapters(out_dir)
    adapter = None
    if evals:
        scored = [(loss, step) for step, loss in evals if step in saved]
        adapter = saved[min(scored)[1]] if scored else None
    if adapter is None and saved:
        adapter = saved[-1] if -1 in saved else saved[max(saved)]
    volume.commit()
    ok = rc in (0, "early_stop")
    return {
        "rc": rc,
        "seconds": secs,
        "adapter": adapter,
        "saved_steps": sorted(saved),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "eval_losses": evals,
        "log_tail": [] if ok else tail(log, 40),
    }


@app.function(image=blackwell_image, cpu=6, memory=98304, volumes=VOL, timeout=35 * 60)
def merge_nemotron(adapter: str, out_name: str) -> dict:
    out = ROOT / EXP / out_name
    log = ROOT / EXP / f"{out_name}.log"
    rc, secs = run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter,
            "--output_dir",
            str(out),
            "--streaming",
        ],
        log,
        30 * 60,
    )
    volume.commit()
    return {"rc": rc, "seconds": secs, "merged": str(out) if rc == 0 else None, "log_tail": [] if rc == 0 else tail(log, 40)}


@app.function(image=vllm_image, gpu="H200", cpu=4, memory=98304, volumes=VOL, timeout=35 * 60)
def rollout_nemotron(
    variant: str,
    model_path: str,
    seed: int = 101,
    n_true: int = 800,
    n_false: int = 800,
    max_mixed: int = 200,
    max_unanimous: int = 40,
    target_true_share: float = 0.54,
) -> dict:
    work = ROOT / EXP / variant
    out = work / "raw_groups.jsonl"
    log = work / "rollout.log"
    cmd = [
        "python",
        "/opt/sepsis/rollout_port_veto.py",
        "--model",
        model_path,
        "--prompts",
        str(DATA_DIR / "grpo-prompts.jsonl"),
        "--out",
        str(out),
        "--n",
        "8",
        "--temperature",
        "1.0",
        "--n-true",
        str(n_true),
        "--n-false",
        str(n_false),
        "--max-mixed",
        str(max_mixed),
        "--max-unanimous",
        str(max_unanimous),
        "--target-true-share",
        str(target_true_share),
        "--seed",
        str(seed),
        "--trust-remote-code",
        "--mamba-fp32",
    ]
    rc, secs = run(cmd, log, 30 * 60, cwd="/opt/sepsis")
    volume.commit()
    stats_p = Path(f"{out}.stats.json")
    ok = rc == 0 and stats_p.exists()
    return {
        "rc": rc,
        "seconds": secs,
        "raw_groups": str(out) if ok else None,
        "stats": json.loads(stats_p.read_text()) if ok else None,
        "log_tail": [] if ok else tail(log, 35),
    }


@app.function(
    image=blackwell_image,
    cpu=2,
    memory=8192,
    volumes=VOL,
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=35 * 60,
)
def score_wc_nemotron(
    variant: str,
    environment_id: str = "8d39fdd5-ec3b-4b49-9ee8-a6cb289d2fb8",
    region: str = "us",
    policies: str = "0a39c7ef-d61b-4dda-9ff0-a7c569e01012,1a9a1948-c6ea-4b8a-ad38-fa335feac3fe,29867b5d-6cfa-48fc-8c4f-bb2bf19d26c1",
    wc_weight: float = 0.70,
    max_rps: float = 5.5,
) -> dict:
    work = ROOT / EXP / variant
    raw_in = work / "raw_groups.jsonl"
    groups_out = work / "groups.jsonl"
    stats_out = work / "wc-stats.json"
    details_out = work / "wc-details.jsonl"
    log = work / "wc.log"
    cmd = [
        "python",
        "/opt/sepsis/score_wc_groups.py",
        "--in",
        str(raw_in),
        "--out",
        str(groups_out),
        "--stats",
        str(stats_out),
        "--details",
        str(details_out),
        "--round",
        "1",
        "--environment-id",
        environment_id,
        "--region",
        region,
        "--policies",
        policies,
        "--wc-weight",
        str(wc_weight),
        "--max-rps",
        str(max_rps),
    ]
    rc, secs = run(cmd, log, 30 * 60, cwd="/opt/sepsis")
    volume.commit()
    ok = rc == 0 and stats_out.exists()
    return {
        "rc": rc,
        "seconds": secs,
        "groups": str(groups_out) if ok else None,
        "wc_stats": json.loads(stats_out.read_text()) if ok else None,
        "log_tail": [] if ok else tail(log, 35),
    }


@app.function(image=blackwell_image, gpu="B200", cpu=4, memory=98304, volumes=VOL, timeout=60 * 60)
def grpo_train_nemotron(
    variant: str,
    start_model: str,
    groups_path: str,
    lr: float = 3.0e-6,
    kl_beta: float = 0.06,
) -> dict:
    import yaml  # noqa: PLC0415

    work = ROOT / EXP / variant
    out_dir = work / "ckpt"
    recipe = GRPO_RECIPE | {"learning_rate": lr, "kl_beta": kl_beta}
    config = {
        "model_name_or_path": start_model,
        "dataset": [groups_path],
        **recipe,
        "lora_target_modules": LORA_TARGETS,
        "output_dir": str(out_dir),
    }
    work.mkdir(parents=True, exist_ok=True)
    (work / "grpo.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    log = work / "train.log"
    rc, secs = run(["python", "scripts/training/grpo/offline.py", str(work / "grpo.yaml")], log, 55 * 60)
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    losses = [float(x) for x in re.findall(r"'loss': '?(-?[\d.e-]+)", text)]
    saved = find_adapters(out_dir)
    adapter = (saved[-1] if -1 in saved else saved[max(saved)]) if (rc == 0 and saved) else None
    volume.commit()
    return {
        "rc": rc,
        "seconds": secs,
        "adapter": adapter,
        "losses": losses,
        "log_tail": [] if rc == 0 else tail(log, 50),
    }


@app.function(image=vllm_image, gpu="H200", cpu=4, memory=98304, volumes=VOL, timeout=35 * 60)
def run_judge_eval_nemotron(tag: str, model_path: str, seed: int = 0, n_patients: int = 3000) -> dict:
    out = ROOT / EXP / "judge-eval" / f"{tag}-s{seed}"
    log = out / "run.log"
    cmd = [
        "python",
        "/workspace/competition/sepsis/judge_eval.py",
        "--model",
        model_path,
        "--seed",
        str(seed),
        "--n-patients",
        str(n_patients),
        "--trust-remote-code",
        "--mamba-fp32",
        "--chat-template",
        "",
        "--out",
        str(out),
    ]
    rc, secs = run(cmd, log, 30 * 60, cwd="/workspace")
    volume.commit()
    summary_p = out / "summary.json"
    return {
        "tag": tag,
        "seed": seed,
        "rc": rc,
        "seconds": secs,
        "summary": json.loads(summary_p.read_text()) if summary_p.exists() else None,
        "log_tail": [] if (rc == 0 and summary_p.exists()) else tail(log, 40),
    }


@app.function(image=vllm_image, gpu="H200", cpu=4, memory=98304, volumes=VOL, timeout=30 * 60)
def run_general_check_nemotron(tag: str, model_path: str, mmlu_path: str = "/mnt/halo/general/mmlu-test.parquet") -> dict:
    out = ROOT / EXP / "general" / tag
    out.mkdir(parents=True, exist_ok=True)
    srv_log = out / "vllm-server.log"
    chk_log = out / "check.log"
    srv_f = open(srv_log, "w", encoding="utf-8")
    server = subprocess.Popen(
        [
            "vllm",
            "serve",
            model_path,
            "--served-model-name",
            tag,
            "--port",
            "8000",
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "256",
            "--gpu-memory-utilization",
            "0.9",
            "--trust-remote-code",
            "--mamba-ssm-cache-dtype",
            "float32",
            "--reasoning-parser",
            "nemotron_v3",
        ],
        stdout=srv_f,
        stderr=subprocess.STDOUT,
    )
    t0, up = time.time(), False
    while time.time() - t0 < 600 and server.poll() is None:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5):
                up = True
                break
        except Exception:  # noqa: BLE001
            time.sleep(5)
    result = {"tag": tag, "model_path": model_path, "server_up": up, "startup_s": round(time.time() - t0, 1)}
    try:
        if up:
            rc, secs = run(
                [
                    "python",
                    "/opt/eval/general_check.py",
                    "--model",
                    tag,
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--mmlu",
                    mmlu_path,
                    "--extra-body",
                    '{"chat_template_kwargs": {"enable_thinking": false}}',
                    "--seed",
                    "0",
                    "--out",
                    str(out),
                ],
                chk_log,
                15 * 60,
                cwd="/opt/eval",
            )
            result["rc"] = rc
            result["seconds"] = secs
            summary_p = out / "summary.json"
            result["summary"] = json.loads(summary_p.read_text()) if summary_p.exists() else None
            if not result["summary"]:
                result["log_tail"] = tail(chk_log, 30)
        else:
            result["server_log_tail"] = tail(srv_log, 40)
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        srv_f.close()
    volume.commit()
    return result


@app.function(image=blackwell_image, cpu=1, memory=2048, volumes=VOL, timeout=4 * 60 * 60)
def full_nemotron_pipeline(reuse_sft: bool = False) -> dict:
    """End-to-end ft-nemotron pipeline: Base 3-seed + SFT -> Rollout -> WC-3 Policy Score -> Offline GRPO -> Trained 3-seed."""
    t_all = time.time()
    report: dict = {"exp": EXP, "base_model": BASE_MODEL, "stages": {}}

    if reuse_sft:
        sft = ROOT / EXP / "sft-bal"
        log = (sft / "train.log").read_text(encoding="utf-8", errors="replace")
        saved = find_adapters(sft / "ckpt")
        scored = [(loss, step) for step, loss in eval_losses(log, SFT_RECIPE["eval_steps"]) if step in saved]
        if not scored:
            raise RuntimeError("No saved SFT checkpoint has a recorded validation loss")
        loss, step = min(scored)
        tr_sft = {"adapter": saved[step], "step": step, "eval_loss": loss, "reused": True}
        print(f"[STAGE 1] Reusing SFT checkpoint {step} (validation loss {loss})", flush=True)
        base_judge_calls, base_gen_call = {}, None
        report["stages"]["base_judge"] = {
            str(s): {"summary": json.loads((ROOT / EXP / "judge-eval" / f"base-s{s}" / "summary.json").read_text())}
            for s in (0, 1, 2)
        }
        report["stages"]["base_general"] = {
            "summary": json.loads((ROOT / EXP / "general" / "base" / "summary.json").read_text())
        }
    else:
        base_judge_calls = {s: run_judge_eval_nemotron.spawn("base", BASE_MODEL, s, 3000) for s in (0, 1, 2)}
        base_gen_call = run_general_check_nemotron.spawn("base", BASE_MODEL)
        print("[STAGE 1] Launching Nemotron 3.5 Lightning LoRA SFT on 1x B200...", flush=True)
        tr_sft = sft_train_nemotron.remote("sft-bal", max_steps=250, lr=5.0e-5, patience=3)
    report["stages"]["sft_train"] = tr_sft
    if not tr_sft.get("adapter"):
        report["stages"]["base_general"] = base_gen_call.get()
        report["stages"]["base_judge"] = {str(s): c.get() for s, c in base_judge_calls.items()}
        return report

    print(f"[STAGE 1b] Merging SFT adapter {tr_sft['adapter']}...", flush=True)
    mg_sft = merge_nemotron.remote(tr_sft["adapter"], "merged-sft-bal")
    report["stages"]["sft_merge"] = mg_sft
    if not mg_sft.get("merged"):
        return report

    variant = "grpo-wc3-r1"
    print("[STAGE 2a] Sampling vLLM rollouts from merged SFT on H200...", flush=True)
    ro = rollout_nemotron.remote(variant, mg_sft["merged"], seed=303, n_true=800, n_false=800, max_mixed=200, max_unanimous=40, target_true_share=0.54)
    report["stages"]["rollout"] = ro
    if not ro.get("raw_groups"):
        return report

    print("[STAGE 2b] Scoring 240 rollout groups with 3 White Circle clinical policies...", flush=True)
    wc = score_wc_nemotron.remote(variant)
    report["stages"]["whitecircle"] = wc
    if not wc.get("groups"):
        return report

    print("[STAGE 2c] Training Halo 1.3.0 Offline DAPO GRPO on 1x B200...", flush=True)
    tr_grpo = grpo_train_nemotron.remote(variant, mg_sft["merged"], wc["groups"], lr=3.0e-6, kl_beta=0.06)
    report["stages"]["grpo_train"] = tr_grpo
    if not tr_grpo.get("adapter"):
        return report

    print(f"[STAGE 2d] Merging GRPO adapter {tr_grpo['adapter']}...", flush=True)
    mg_grpo = merge_nemotron.remote(tr_grpo["adapter"], f"merged-{variant}")
    report["stages"]["grpo_merge"] = mg_grpo
    if not mg_grpo.get("merged"):
        return report

    print("[STAGE 3] Launching 3-seed Hospital B judge_eval + general_check on merged GRPO...", flush=True)
    tr_judge_calls = {s: run_judge_eval_nemotron.spawn(variant, mg_grpo["merged"], s, 3000) for s in (0, 1, 2)}
    tr_gen_call = run_general_check_nemotron.spawn(variant, mg_grpo["merged"])

    if base_gen_call is not None:
        report["stages"]["base_general"] = base_gen_call.get()
        report["stages"]["base_judge"] = {str(s): c.get() for s, c in base_judge_calls.items()}
    report["stages"]["trained_general"] = tr_gen_call.get()
    report["stages"]["trained_judge"] = {str(s): c.get() for s, c in tr_judge_calls.items()}
    report["total_seconds"] = round(time.time() - t_all, 1)
    report["finished"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

    out = ROOT / EXP / "pipeline-report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def run_all(reuse_sft: bool = False) -> None:
    print(json.dumps(full_nemotron_pipeline.remote(reuse_sft), indent=1))
