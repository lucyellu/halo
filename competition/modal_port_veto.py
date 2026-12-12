"""Tasks 2, 4, and 6 on Modal (Halo 1.3.0 Hopper + vLLM 0.32.0 images, volume `halo-runs`).

Entrypoints (always launch with `modal run --detach`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`):
  ::sft       Task 2a: Halo 1.3.0 LoRA SFT on /port-veto/data/{sft-train,sft-val}.jsonl (early stopping),
              streaming CPU merge, and vLLM veto eval of base + SFT on B alarms + A-val.
  ::grpo      Task 2b: Multi-round offline GRPO (rollout on H100 -> White Circle policy scoring on CPU at <=4.5 rps
              -> Halo 1.3.0 offline GRPO on H100 -> CPU merge -> vLLM veto eval on B alarms + A-val).
  ::cal_d     Task 4:  Cheap A-test hourly calibration eval of /d/gpt-oss-20b/merged on /cal-d/data/llm-prompts-A.jsonl.
  ::general   Task 6:  eval/general_check.py against vllm serve for base gpt-oss and trained veto checkpoint.
  ::general_base_template  eval/general_check.py with the base model's Harmony template (default reasoning, openai_gptoss
              reasoning parser); the reported general-skills numbers. Pass --model-path unsloth/gpt-oss-20b-BF16 for base.
  ::template_swap_check    seed-0 judge_eval with only chat_template.jinja swapped vs a same-template control.
  ::repair    Arithmetic repair stage (LoRA SFT from merged grpo-wc3-live-r1 on sepsis + reasoning math rows). Built but
              not run: the template change alone restored arithmetic (results/repair).
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

GPU_USD_H = 3.95 + 4 * 0.047 + 64 * 0.008
CPU_USD_H = 4 * 0.047 + 32 * 0.008
ROOT = Path("/mnt/halo")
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
BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
CHAT_TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja"
ASSISTANT_TMPL = "<|start|>assistant<|channel|>final<|message|>"
HARMONY_TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
HARMONY_ASSISTANT_TMPL = "<|start|>assistant"
REPAIR_TEMPLATE = "competition/sepsis/gpt-oss-multiturn-thinking.jinja"
BASE_HARMONY_TEMPLATE = "competition/sepsis/gpt-oss-base-harmony.jinja"  # unsloth/gpt-oss-20b-BF16 hub file, verbatim
WC3_MERGED = "/mnt/halo/port-veto/gpt-oss-20b/merged-grpo-wc3-live-r1"

SFT_RECIPE = {
    "conversation_field": "messages",
    "test_size": None,
    "use_peft": True,
    "lora_r": 32,
    "lora_alpha": 64,
    "moe_balancing": "none",
    "packing": True,
    "max_length": 4096,
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "gradient_checkpointing": True,
    "max_steps": 500,
    "learning_rate": 2.0e-5,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 20,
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
    "loss_type": "dapo",
    "advantage_method": "z_norm",
    "kl_beta": 0.05,
    "min_log_prob": -1.0,
    "drop_degenerate_groups": True,
    "use_chunked_grpo_logprobs": True,
    "max_prompt_length": 6144,
    "max_completion_length": 256,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 16,
    "gradient_checkpointing": True,
    "num_train_epochs": 1.0,
    "learning_rate": 5.0e-6,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 5,
    "save_strategy": "steps",
    "save_steps": 50,
    "save_only_model": True,
    "logging_steps": 5,
    "logging_first_step": True,
    "report_to": "none",
    "remove_unused_columns": False,
    "seed": 0,
}

app = modal.App("halo-port-veto")
repo = Path(__file__).resolve().parents[1]
sepsis = Path(__file__).resolve().parent / "sepsis"

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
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
    .add_local_file(sepsis / "build_cot_sft.py", "/opt/sepsis/build_cot_sft.py")
    .add_local_file(sepsis / "build_repair_sft.py", "/opt/sepsis/build_repair_sft.py")
)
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
    .add_local_file(repo / REPAIR_TEMPLATE, f"/workspace/{REPAIR_TEMPLATE}")
)
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "ln -sf $(command -v python3) /usr/local/bin/python",
        "python -m pip install -q 'modal==1.7.0' pandas pyarrow certifi && python -c 'import vllm, grpclib; print(vllm.__version__)'",
    )
    .env({k: v for k, v in HF_ENV.items() if k != "TQDM_DISABLE"} | {"HF_HUB_OFFLINE": "1"})
    .add_local_file(repo / CHAT_TEMPLATE, f"/workspace/{CHAT_TEMPLATE}")
    .add_local_file(repo / HARMONY_TEMPLATE, f"/workspace/{HARMONY_TEMPLATE}")
    .add_local_file(repo / BASE_HARMONY_TEMPLATE, f"/workspace/{BASE_HARMONY_TEMPLATE}")
    .add_local_file(sepsis / "reward.py", "/opt/sepsis/reward.py")
    .add_local_file(sepsis / "board.py", "/opt/sepsis/board.py")
    .add_local_file(sepsis / "eval_vllm.py", "/opt/sepsis/eval_vllm.py")
    .add_local_file(sepsis / "rollout_port_veto.py", "/opt/sepsis/rollout_port_veto.py")
    .add_local_file(sepsis / "veto_vllm.py", "/opt/sepsis/veto_vllm.py")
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


@app.function(image=train_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=75 * 60)
def sft_train(
    exp: str,
    max_steps: int = 500,
    lr: float = 2.0e-5,
    patience: int = 3,
    train_file: str = "sft-train.jsonl",
    variant: str = "sft",
    grad_accum: int = 8,
) -> dict:
    import yaml  # noqa: PLC0415
    from datasets import DatasetDict, load_dataset  # noqa: PLC0415

    work = ROOT / exp / "gpt-oss-20b" / variant
    out_dir = work / "ckpt"
    data = ROOT / exp / "data"
    dd_dir = data / f"{variant}-dd"
    if not dd_dir.exists():
        files = {"train": str(data / train_file), "test": str(data / "sft-val.jsonl")}
        DatasetDict(load_dataset("json", data_files=files)).save_to_disk(str(dd_dir))
    recipe = SFT_RECIPE | {"max_steps": max_steps, "learning_rate": lr, "gradient_accumulation_steps": grad_accum}
    config = {
        "model_name_or_path": BASE_MODEL,
        "dataset": [str(dd_dir)],
        **recipe,
        "chat_template": CHAT_TEMPLATE,
        "force_chat_template": True,
        "assistant_message_template": ASSISTANT_TMPL,
        "lora_target_modules": LORA_TARGETS,
        "output_dir": str(out_dir),
    }
    work.mkdir(parents=True, exist_ok=True)
    (work / "sft.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    log = work / "train.log"
    rc, secs = run_until_plateau(
        ["python", "scripts/training/sft.py", str(work / "sft.yaml")],
        log,
        70 * 60,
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


@app.function(image=train_image, cpu=4, memory=32768, volumes=VOL, timeout=30 * 60)
def merge(exp: str, adapter: str, out_name: str) -> dict:
    out = ROOT / exp / "gpt-oss-20b" / out_name
    log = ROOT / exp / "gpt-oss-20b" / f"{out_name}.log"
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
        25 * 60,
    )
    volume.commit()
    return {"rc": rc, "seconds": secs, "merged": str(out) if rc == 0 else None, "log_tail": [] if rc == 0 else tail(log)}


@app.function(image=vllm_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=50 * 60)
def eval_veto(exp: str, tag: str, model_path: str, max_tokens: int = 96) -> dict:
    """Evaluate a model on B veto prompts + A-val with veto_vllm.py (forced prefix -> P(veto) + full reason)."""
    data = ROOT / exp / "data"
    out = ROOT / exp / "gpt-oss-20b" / f"eval-{tag}"
    log = ROOT / exp / "gpt-oss-20b" / f"eval-{tag}.log"
    cmd = [
        "python",
        "/opt/sepsis/veto_vllm.py",
        "--model",
        model_path,
        "--out",
        str(out),
        "--max-tokens",
        str(max_tokens),
        "--chat-template",
        f"/workspace/{CHAT_TEMPLATE}",
        "--data",
        f"a-val={data / 'sft-val.jsonl'}",
        f"b-veto={data / 'b-veto-prompts.jsonl'}",
    ]
    t0 = time.time()
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd="/opt/sepsis")
        while proc.poll() is None:
            time.sleep(60)
            volume.commit()
    volume.commit()
    timing = json.loads((out / "timing.json").read_text()) if (out / "timing.json").exists() else None
    return {
        "tag": tag,
        "rc": proc.returncode,
        "seconds": round(time.time() - t0, 1),
        "timing": timing,
        "log_tail": [] if proc.returncode == 0 else tail(log, 30),
    }


@app.function(image=vllm_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=30 * 60)
def rollout_sample(
    exp: str,
    variant: str,
    model_path: str,
    seed: int = 0,
    n_true: int = 800,
    n_false: int = 800,
    max_mixed: int = 250,
    max_unanimous: int = 50,
    target_true_share: float = 0.75,
    temperature: float = 1.0,
) -> dict:
    work = ROOT / exp / "gpt-oss-20b" / variant
    out = work / "raw_groups.jsonl"
    log = work / "rollout.log"
    cmd = [
        "python",
        "/opt/sepsis/rollout_port_veto.py",
        "--model",
        model_path,
        "--prompts",
        str(ROOT / exp / "data" / "grpo-prompts.jsonl"),
        "--out",
        str(out),
        "--n",
        "8",
        "--temperature",
        str(temperature),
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
        "--chat-template",
        f"/workspace/{CHAT_TEMPLATE}",
    ]
    rc, secs = run(cmd, log, 25 * 60, cwd="/opt/sepsis")
    volume.commit()
    stats_p = Path(f"{out}.stats.json")
    ok = rc == 0 and stats_p.exists()
    return {
        "rc": rc,
        "seconds": secs,
        "raw_groups": str(out) if ok else None,
        "stats": json.loads(stats_p.read_text()) if ok else None,
        "log_tail": [] if ok else tail(log, 30),
    }


@app.function(
    image=train_image,
    cpu=2,
    memory=8192,
    volumes=VOL,
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=45 * 60,
)
def score_wc(
    exp: str,
    variant: str,
    round_idx: int,
    environment_id: str,
    region: str = "us",
    policies: str = "",
    use_inline: bool = False,
    wc_weight: float = 0.6,
    max_rps: float = 4.5,
) -> dict:
    work = ROOT / exp / "gpt-oss-20b" / variant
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
        str(round_idx),
        "--environment-id",
        environment_id,
        "--region",
        region,
        "--wc-weight",
        str(wc_weight),
        "--max-rps",
        str(max_rps),
    ]
    if policies:
        cmd += ["--policies", policies]
    if use_inline:
        cmd += ["--inline-policies", "/opt/sepsis/whitecircle_policies.json"]
    rc, secs = run(cmd, log, 40 * 60, cwd="/opt/sepsis")
    volume.commit()
    ok = rc == 0 and stats_out.exists()
    return {
        "rc": rc,
        "seconds": secs,
        "groups": str(groups_out) if ok else None,
        "wc_stats": json.loads(stats_out.read_text()) if ok else None,
        "log_tail": [] if ok else tail(log, 30),
    }


@app.function(image=train_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=60 * 60)
def grpo_train(
    exp: str,
    variant: str,
    base_model: str,
    groups_path: str,
    lr: float = 5.0e-6,
    kl_beta: float = 0.05,
    seed: int = 0,
) -> dict:
    import yaml  # noqa: PLC0415

    work = ROOT / exp / "gpt-oss-20b" / variant
    out_dir = work / "ckpt"
    recipe = GRPO_RECIPE | {"learning_rate": lr, "kl_beta": kl_beta, "seed": seed}
    config = {
        "model_name_or_path": base_model,
        "dataset": [groups_path],
        **recipe,
        "chat_template": CHAT_TEMPLATE,
        "force_chat_template": True,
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


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=4 * 60 * 60)
def sft_pipeline(
    exp: str = "port-veto",
    max_steps: int = 500,
    lr: float = 2.0e-5,
    eval_base: bool = True,
    train_file: str = "sft-train.jsonl",
    variant: str = "sft",
    grad_accum: int = 8,
) -> dict:
    report = {"exp": exp, "stage": variant, "stages": {}}
    base_call = eval_veto.spawn(exp, "base", BASE_MODEL, 96) if eval_base else None
    trained = sft_train.remote(exp, max_steps=max_steps, lr=lr, train_file=train_file, variant=variant, grad_accum=grad_accum)
    report["stages"]["sft_train"] = trained
    if trained.get("adapter"):
        merged = merge.remote(exp, trained["adapter"], f"merged-{variant}")
        report["stages"]["merge_sft"] = merged
        if merged.get("merged"):
            report["stages"]["eval_sft"] = eval_veto.remote(exp, variant, merged["merged"], 96)
    if base_call is not None:
        report["stages"]["eval_base"] = base_call.get()
    report["finished"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    out = ROOT / exp / "gpt-oss-20b" / f"{variant}-report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    volume.commit()
    return report


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=6 * 60 * 60)
def grpo_pipeline(
    exp: str = "port-veto",
    rounds: int = 2,
    start_model: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-sft",
    prefix: str = "grpo-wc",
    environment_id: str = "",
    region: str = "us",
    policies: str = "",
    use_inline: bool = False,
    wc_weight: float = 0.6,
    target_true_share: float = 0.75,
    max_mixed: int = 250,
    max_unanimous: int = 50,
    temperature: float = 1.0,
    lr: float = 5.0e-6,
    kl_beta: float = 0.05,
    live_sinks: bool = True,
) -> dict:
    report = {"exp": exp, "prefix": prefix, "live_sinks": live_sinks, "rounds": []}
    current_model = start_model
    for r in range(1, rounds + 1):
        variant = f"{prefix}-r{r}"
        r_rep = {"round": r, "variant": variant, "start_model": current_model}
        raw_existing = ROOT / exp / "gpt-oss-20b" / variant / "raw_groups.jsonl"
        if raw_existing.exists():
            roll = {"reused": str(raw_existing), "raw_groups": str(raw_existing)}
        else:
            roll = rollout_sample.remote(
                exp,
                variant,
                current_model,
                seed=r * 100,
                max_mixed=max_mixed,
                max_unanimous=max_unanimous,
                target_true_share=target_true_share,
                temperature=temperature,
            )
        r_rep["rollout"] = roll
        if not roll.get("raw_groups"):
            report["rounds"].append(r_rep)
            break
        wc = score_wc.remote(
            exp,
            variant,
            r,
            environment_id,
            region=region,
            policies=policies,
            use_inline=use_inline,
            wc_weight=wc_weight,
        )
        r_rep["whitecircle"] = wc
        if not wc.get("groups"):
            report["rounds"].append(r_rep)
            break
        tr_fn = grpo_train_live if live_sinks else grpo_train
        tr = tr_fn.remote(exp, variant, current_model, wc["groups"], lr=lr, kl_beta=kl_beta, seed=r)
        r_rep["grpo_train"] = tr
        if not tr.get("adapter"):
            report["rounds"].append(r_rep)
            break
        mg = merge.remote(exp, tr["adapter"], f"merged-{variant}")
        r_rep["merge"] = mg
        if not mg.get("merged"):
            report["rounds"].append(r_rep)
            break
        current_model = mg["merged"]
        gen_call = run_general_check.spawn(variant, current_model)
        eval_call = eval_veto.spawn(exp, variant, current_model, 96)
        r_rep["general_check"] = gen_call.get()
        r_rep["eval"] = eval_call.get()
        report["rounds"].append(r_rep)
        out = ROOT / exp / "gpt-oss-20b" / f"{prefix}-report.json"
        out.write_text(json.dumps(report, indent=1) + "\n")
        volume.commit()
    report["finished"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    out = ROOT / exp / "gpt-oss-20b" / f"{prefix}-report.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    volume.commit()
    return report


@app.function(image=vllm_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=25 * 60)
def eval_cal_d() -> dict:
    """Task 4: score /d/gpt-oss-20b/merged on A-test hourly prompts (first decision token -> P(alarm))."""
    out = ROOT / "cal-d" / "d"
    log = ROOT / "cal-d" / "d.log"
    cmd = [
        "python",
        "/opt/sepsis/veto_vllm.py",
        "--model",
        "/mnt/halo/d/gpt-oss-20b/merged",
        "--out",
        str(out),
        "--max-tokens",
        "4",
        "--chat-template",
        f"/workspace/{CHAT_TEMPLATE}",
        "--data",
        f"a-test={ROOT / 'cal-d' / 'data' / 'llm-prompts-A.jsonl'}",
    ]
    rc, secs = run(cmd, log, 20 * 60, cwd="/opt/sepsis")
    volume.commit()
    return {"rc": rc, "seconds": secs, "log_tail": [] if rc == 0 else tail(log, 25)}


@app.function(image=vllm_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=30 * 60)
def run_general_check(
    tag: str,
    model_path: str,
    mmlu_path: str = "/mnt/halo/general/mmlu-test.parquet",
    chat_template: str = CHAT_TEMPLATE,
    reasoning_parser: bool = False,
) -> dict:
    """Task 6: serve model via vLLM OpenAI server on localhost:8000 and run eval/general_check.py unchanged.

    reasoning_parser adds the toolkit's gpt-oss reasoning parser, which moves the analysis channel out of
    `content`; needed whenever the template lets the model reason (the Harmony templates).
    """
    parser_args = (
        ["--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss"]
        if reasoning_parser
        else []
    )
    out = ROOT / "general" / tag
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
            "--gpu-memory-utilization",
            "0.9",
            "--chat-template",
            f"/workspace/{chat_template}",
            *parser_args,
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
    result = {
        "tag": tag,
        "model_path": model_path,
        "chat_template": chat_template,
        "reasoning_parser": reasoning_parser,
        "server_up": up,
        "startup_s": round(time.time() - t0, 1),
    }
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


@app.local_entrypoint()
def sft(
    max_steps: int = 500,
    lr: float = 2.0e-5,
    eval_base: bool = True,
    train_file: str = "sft-train.jsonl",
    variant: str = "sft",
    grad_accum: int = 8,
) -> None:
    print(json.dumps(sft_pipeline.remote("port-veto", max_steps, lr, eval_base, train_file, variant, grad_accum), indent=1))


@app.local_entrypoint()
def grpo(
    rounds: int = 2,
    start_model: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-sft",
    prefix: str = "grpo-wc",
    environment_id: str = "",
    region: str = "us",
    policies: str = "",
    use_inline: bool = False,
    wc_weight: float = 0.6,
    target_true_share: float = 0.75,
    max_mixed: int = 250,
    max_unanimous: int = 50,
    temperature: float = 1.0,
    lr: float = 2.0e-6,
    kl_beta: float = 0.08,
    live_sinks: bool = True,
) -> None:
    print(
        json.dumps(
            grpo_pipeline.remote(
                "port-veto",
                rounds,
                start_model,
                prefix,
                environment_id,
                region,
                policies,
                use_inline,
                wc_weight,
                target_true_share,
                max_mixed,
                max_unanimous,
                temperature,
                lr,
                kl_beta,
                live_sinks,
            ),
            indent=1,
        )
    )


@app.local_entrypoint()
def eval_only(tag: str = "base", model_path: str = BASE_MODEL, max_tokens: int = 96) -> None:
    print(json.dumps(eval_veto.remote("port-veto", tag, model_path, max_tokens), indent=1))


@app.local_entrypoint()
def rollout_only(
    variant: str = "grpo-wc-r1",
    model_path: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-sft",
    seed: int = 100,
    temperature: float = 1.0,
    n_true: int = 800,
    n_false: int = 800,
    max_mixed: int = 250,
    max_unanimous: int = 50,
    target_true_share: float = 0.75,
) -> None:
    print(
        json.dumps(
            rollout_sample.remote(
                "port-veto",
                variant,
                model_path,
                seed=seed,
                n_true=n_true,
                n_false=n_false,
                max_mixed=max_mixed,
                max_unanimous=max_unanimous,
                target_true_share=target_true_share,
                temperature=temperature,
            ),
            indent=1,
        )
    )


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=3 * 60 * 60)
def grpo_v6_pipeline(
    exp: str = "port-veto",
    raw_groups_path: str = "/mnt/halo/port-veto/gpt-oss-20b/grpo-wc-r1/raw_groups.jsonl",
    start_model: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-sft",
    variant: str = "grpo-v6-r1",
    lr: float = 5.0e-6,
    kl_beta: float = 0.05,
    live_sinks: bool = False,
    balance_classes: bool = False,
) -> dict:
    """Ablation: Halo offline GRPO with reward v6 alone (no White Circle term) on the exact same rollout groups."""
    work = ROOT / exp / "gpt-oss-20b" / variant
    work.mkdir(parents=True, exist_ok=True)
    groups_out = work / "groups.jsonl"
    raw = [json.loads(line) for line in Path(raw_groups_path).read_text(encoding="utf-8").splitlines() if line]
    mixed = [g for g in raw if len(set(g["v6_rewards"])) > 1]
    if balance_classes:
        pos = [g for g in mixed if g.get("true_alarm")]
        neg = [g for g in mixed if not g.get("true_alarm")]
        k = min(len(pos), len(neg))
        mixed = pos[:k] + neg[:k]
    kept = len(mixed)
    with open(groups_out, "w", encoding="utf-8", newline="\n") as f:
        for g in mixed:
            f.write(json.dumps({"prompt": g["prompt"], "completions": g["completions"], "rewards": g["v6_rewards"]}) + "\n")
    volume.commit()
    report = {"exp": exp, "variant": variant, "groups": kept, "start_model": start_model, "live_sinks": live_sinks}
    tr_fn = grpo_train_live if live_sinks else grpo_train
    tr = tr_fn.remote(exp, variant, start_model, str(groups_out), lr=lr, kl_beta=kl_beta, seed=1)
    report["grpo_train"] = tr
    if tr.get("adapter"):
        mg = merge.remote(exp, tr["adapter"], f"merged-{variant}")
        report["merge"] = mg
        if mg.get("merged"):
            gen_call = run_general_check.spawn(variant, mg["merged"])
            eval_call = eval_veto.spawn(exp, variant, mg["merged"], 96)
            report["general_check"] = gen_call.get()
            report["eval"] = eval_call.get()
    report["finished"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    (work / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def grpo_v6(
    variant: str = "grpo-v6-r1",
    start_model: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-sft",
    raw_groups: str = "/mnt/halo/port-veto/gpt-oss-20b/grpo-wc-r1/raw_groups.jsonl",
    lr: float = 5.0e-6,
    kl_beta: float = 0.05,
    live_sinks: bool = False,
    balance_classes: bool = False,
) -> None:
    print(
        json.dumps(
            grpo_v6_pipeline.remote(
                "port-veto",
                raw_groups,
                start_model,
                variant,
                lr,
                kl_beta,
                live_sinks,
                balance_classes,
            ),
            indent=1,
        )
    )


@app.function(image=blackwell_image, gpu="B200", cpu=4, memory=65536, volumes=VOL, timeout=75 * 60)
def sft_train_live(
    exp: str,
    max_steps: int = 350,
    lr: float = 3.0e-5,
    patience: int = 3,
    train_file: str = "sft-train-bal.jsonl",
    variant: str = "sft-live",
    grad_accum: int = 4,
    val_file: str = "sft-val.jsonl",
    chat_template: str = CHAT_TEMPLATE,
    assistant_tmpl: str = ASSISTANT_TMPL,
    base_model: str = BASE_MODEL,
    step_interval: int | None = None,
    warmup_steps: int | None = None,
) -> dict:
    """LoRA SFT on Blackwell with FA4 and reset_sinks=false so pretrained attention sinks stay live.

    step_interval overrides the recipe's eval and save interval; warmup_steps overrides its warmup."""
    import yaml  # noqa: PLC0415
    from datasets import DatasetDict, load_dataset  # noqa: PLC0415

    work = ROOT / exp / "gpt-oss-20b" / variant
    out_dir = work / "ckpt"
    data = ROOT / exp / "data"
    dd_dir = data / f"{variant}-dd"
    if not dd_dir.exists():
        files = {"train": str(data / train_file), "test": str(data / val_file)}
        DatasetDict(load_dataset("json", data_files=files)).save_to_disk(str(dd_dir))
    recipe = SFT_RECIPE | {
        "max_steps": max_steps,
        "learning_rate": lr,
        "gradient_accumulation_steps": grad_accum,
        "reset_sinks": False,
        "attn_implementation": "flash_attention_4",
    }
    if step_interval:
        recipe |= {"eval_steps": step_interval, "save_steps": step_interval}
    if warmup_steps is not None:
        recipe["warmup_steps"] = warmup_steps
    config = {
        "model_name_or_path": base_model,
        "dataset": [str(dd_dir)],
        **recipe,
        "chat_template": chat_template,
        "force_chat_template": True,
        "assistant_message_template": assistant_tmpl,
        "lora_target_modules": LORA_TARGETS,
        "output_dir": str(out_dir),
    }
    work.mkdir(parents=True, exist_ok=True)
    (work / "sft.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    log = work / "train.log"
    rc, secs = run_until_plateau(
        ["python", "scripts/training/sft.py", str(work / "sft.yaml")],
        log,
        70 * 60,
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


@app.function(image=blackwell_image, gpu="B200", cpu=4, memory=65536, volumes=VOL, timeout=60 * 60)
def grpo_train_live(
    exp: str,
    variant: str,
    base_model: str,
    groups_path: str,
    lr: float = 5.0e-6,
    kl_beta: float = 0.05,
    seed: int = 0,
) -> dict:
    """Halo offline GRPO on Blackwell with FA4 and reset_sinks=false so pretrained attention sinks stay live."""
    import yaml  # noqa: PLC0415

    work = ROOT / exp / "gpt-oss-20b" / variant
    out_dir = work / "ckpt"
    recipe = GRPO_RECIPE | {
        "learning_rate": lr,
        "kl_beta": kl_beta,
        "seed": seed,
        "reset_sinks": False,
        "attn_implementation": "flash_attention_4",
    }
    config = {
        "model_name_or_path": base_model,
        "dataset": [groups_path],
        **recipe,
        "chat_template": CHAT_TEMPLATE,
        "force_chat_template": True,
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


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=4 * 60 * 60)
def sft_live_pipeline(
    exp: str = "port-veto",
    max_steps: int = 350,
    lr: float = 3.0e-5,
    train_file: str = "sft-train-bal.jsonl",
    variant: str = "sft-live",
    grad_accum: int = 4,
) -> dict:
    report = {"exp": exp, "stage": variant, "stages": {}}
    trained = sft_train_live.remote(
        exp, max_steps=max_steps, lr=lr, train_file=train_file, variant=variant, grad_accum=grad_accum
    )
    report["stages"]["sft_train"] = trained
    if trained.get("adapter"):
        merged = merge.remote(exp, trained["adapter"], f"merged-{variant}")
        report["stages"]["merge"] = merged
        if merged.get("merged"):
            gen_call = run_general_check.spawn(variant, merged["merged"])
            eval_call = eval_veto.spawn(exp, variant, merged["merged"], 96)
            report["stages"]["general_check"] = gen_call.get()
            report["stages"]["eval_veto"] = eval_call.get()
    report["finished"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    out = ROOT / exp / "gpt-oss-20b" / f"{variant}-report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def sft_live(
    max_steps: int = 350,
    lr: float = 3.0e-5,
    train_file: str = "sft-train-bal.jsonl",
    variant: str = "sft-live",
    grad_accum: int = 4,
) -> None:
    print(json.dumps(sft_live_pipeline.remote("port-veto", max_steps, lr, train_file, variant, grad_accum), indent=1))


@app.function(image=vllm_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=45 * 60)
def run_judge_eval(
    tag: str,
    model_path: str,
    seed: int = 0,
    n_patients: int = 3000,
    chat_template: str = CHAT_TEMPLATE,
    max_tokens: int = 96,
) -> dict:
    """Task 5 verification: run the exact single-command judges' eval script on 1 H100."""
    out = ROOT / "judge-test" / f"{tag}-s{seed}"
    log = ROOT / "judge-test" / f"{tag}-s{seed}.log"
    cmd = [
        "python",
        "/workspace/competition/sepsis/judge_eval.py",
        "--model",
        model_path,
        "--seed",
        str(seed),
        "--n-patients",
        str(n_patients),
        "--chat-template",
        f"/workspace/{chat_template}",
        "--max-tokens",
        str(max_tokens),
        "--out",
        str(out),
    ]
    rc, secs = run(cmd, log, 40 * 60, cwd="/workspace")
    volume.commit()
    summary_p = out / "summary.json"
    summary = json.loads(summary_p.read_text()) if summary_p.exists() else None
    return {"tag": tag, "seed": seed, "rc": rc, "seconds": secs, "summary": summary, "log_tail": [] if summary else tail(log, 30)}


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=3 * 60 * 60)
def sft_cot_pipeline(
    exp: str = "port-veto",
    max_steps: int = 350,
    lr: float = 3.0e-5,
    variant: str = "sft-live-cot",
    grad_accum: int = 4,
    max_tokens: int = 220,
) -> dict:
    """Short scratchpad + general-replay SFT test on Blackwell B200 -> merge -> general_check + seed-0 judge_eval."""
    report = {"exp": exp, "stage": variant, "stages": {}}
    trained = sft_train_live.remote(
        exp,
        max_steps=max_steps,
        lr=lr,
        train_file="sft-train-cot.jsonl",
        val_file="sft-val-cot.jsonl",
        variant=variant,
        grad_accum=grad_accum,
        chat_template=HARMONY_TEMPLATE,
        assistant_tmpl=HARMONY_ASSISTANT_TMPL,
    )
    report["stages"]["sft_train"] = trained
    if trained.get("adapter"):
        merged = merge.remote(exp, trained["adapter"], f"merged-{variant}")
        report["stages"]["merge"] = merged
        if merged.get("merged"):
            gen_call = run_general_check.spawn(variant, merged["merged"])
            judge_call = run_judge_eval.spawn(
                variant, merged["merged"], 0, 3000, HARMONY_TEMPLATE, max_tokens
            )
            report["stages"]["general_check"] = gen_call.get()
            report["stages"]["judge_eval"] = judge_call.get()
    report["finished"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    out = ROOT / exp / "gpt-oss-20b" / f"{variant}-report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def sft_cot(
    max_steps: int = 350,
    lr: float = 3.0e-5,
    variant: str = "sft-live-cot",
    grad_accum: int = 4,
    max_tokens: int = 220,
) -> None:
    print(json.dumps(sft_cot_pipeline.remote("port-veto", max_steps, lr, variant, grad_accum, max_tokens), indent=1))


@app.local_entrypoint()
def judge_test(trained_model: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-grpo-live-v6-r1", seed: int = 0, n_patients: int = 3000) -> None:
    calls = [
        run_judge_eval.spawn("base", BASE_MODEL, seed, n_patients),
        run_judge_eval.spawn("trained", trained_model, seed, n_patients),
    ]
    print(json.dumps([c.get() for c in calls], indent=1))


@app.local_entrypoint()
def judge_trained_seeds(
    tag: str = "grpo-wc3-live-r1",
    trained_model: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-grpo-wc3-live-r1",
    seeds: str = "1,2",
    n_patients: int = 3000,
) -> None:
    """Run judge_eval.py for specific comma-separated seeds on one trained checkpoint in parallel."""
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    calls = [run_judge_eval.spawn(tag, trained_model, s, n_patients) for s in seed_list]
    print(json.dumps([c.get() for c in calls], indent=1))


@app.local_entrypoint()
def judge_3seed(
    tag: str = "grpo-wc-live-r1",
    trained_model: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-grpo-wc-live-r1",
    n_patients: int = 3000,
    skip_base_s0: bool = True,
) -> None:
    """Run 3-seed judges' eval (seeds 0, 1, 2) in parallel on Modal H100s for base vs trained."""
    calls = []
    for seed in (0, 1, 2):
        if not (skip_base_s0 and seed == 0):
            calls.append(run_judge_eval.spawn("base", BASE_MODEL, seed, n_patients))
        calls.append(run_judge_eval.spawn(tag, trained_model, seed, n_patients))
    print(json.dumps([c.get() for c in calls], indent=1))


@app.local_entrypoint()
def general_one(tag: str = "base", model_path: str = BASE_MODEL) -> None:
    print(json.dumps(run_general_check.remote(tag, model_path), indent=1))


@app.local_entrypoint()
def cal_d() -> None:
    print(json.dumps(eval_cal_d.remote(), indent=1))


@app.local_entrypoint()
def general(trained_model: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-grpo-wc-r2") -> None:
    calls = [
        run_general_check.spawn("base", BASE_MODEL),
        run_general_check.spawn("trained", trained_model),
    ]
    print(json.dumps([c.get() for c in calls], indent=1))


@app.function(
    image=train_image.add_local_file(repo / CHAT_TEMPLATE, f"/workspace/{CHAT_TEMPLATE}").add_local_file(
        repo / BASE_HARMONY_TEMPLATE, f"/workspace/{BASE_HARMONY_TEMPLATE}"
    ),
    cpu=4,
    memory=16384,
    volumes=VOL,
    secrets=[modal.Secret.from_name("hf-secret")],
    timeout=45 * 60,
)
def stage_hf_model_and_data(
    model_dir: str,
    model_repo: str,
    dataset_repo: str,
    model_card_text: str,
    dataset_card_text: str,
    private: bool = True,
    skip_safetensors: bool = True,
) -> dict:
    """Upload model (metadata-only while private to respect HF free private cap, or full BF16 when public) + Hospital-A datasets."""
    from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415

    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("HF_TOKEN missing from hf-secret")
    api = HfApi(token=tok)
    out = {}

    run_dir = ROOT / "port-veto" / "gpt-oss-20b"
    groups_path = run_dir / "grpo-wc3-live-r1" / "groups.jsonl"
    # The Modal merge log for merged-sft-live records this source adapter.
    sft_adapter = run_dir / "sft-live" / "ckpt" / "checkpoint-300"
    training_files = {
        "wc3-scored-groups.jsonl": groups_path,
        "sft-adapter/adapter_config.json": sft_adapter / "adapter_config.json",
        "sft-adapter/adapter_model.safetensors": sft_adapter / "adapter_model.safetensors",
    }
    data_dir = ROOT / "port-veto" / "data"
    for fname in ["sft-train.jsonl", "sft-train-bal.jsonl", "sft-val.jsonl", "grpo-prompts.jsonl"]:
        training_files[fname] = data_dir / fname
    for path in training_files.values():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing training artifact: {path}")
    if not skip_safetensors:
        model_path = Path(model_dir)
        index = json.loads((model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = set(index["weight_map"].values())
        if not shards or any(not (model_path / name).is_file() for name in shards):
            raise FileNotFoundError(f"Incomplete merged checkpoint: {model_path}")

    # 1. Model repo
    t0 = time.time()
    api.create_repo(repo_id=model_repo, repo_type="model", private=private, exist_ok=True)
    if api.repo_info(repo_id=model_repo, repo_type="model").private != private:
        raise RuntimeError(f"Set {model_repo} to the requested visibility before uploading")
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=private, exist_ok=True)
    if api.repo_info(repo_id=dataset_repo, repo_type="dataset").private != private:
        raise RuntimeError(f"Set {dataset_repo} to the requested visibility before uploading")
    ignore = ["README.md", ".gitattributes"]
    if skip_safetensors:
        ignore.append("*.safetensors")
    api.upload_folder(
        folder_path=model_dir,
        repo_id=model_repo,
        repo_type="model",
        ignore_patterns=ignore,
        commit_message=f"Pre-stage {Path(model_dir).name} metadata (private draft)"
        if skip_safetensors
        else f"Upload {Path(model_dir).name} BF16 checkpoint",
    )
    api.create_commit(
        repo_id=model_repo,
        repo_type="model",
        operations=[
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=model_card_text.encode("utf-8")),
            CommitOperationAdd(
                path_in_repo="gpt-oss-multiturn.jinja",
                path_or_fileobj=f"/workspace/{CHAT_TEMPLATE}",
            ),
            # The default template is the base model's own Harmony template, so a plain serve can reason
            # (repair step 0b: arithmetic 0.68 -> 1.00). The merged folder carries the multiturn training
            # template as chat_template.jinja; this replaces it. judge_eval passes the multiturn file itself.
            CommitOperationAdd(
                path_in_repo="chat_template.jinja",
                path_or_fileobj=f"/workspace/{BASE_HARMONY_TEMPLATE}",
            ),
        ],
        commit_message="Stage model card, default Harmony chat template and clinical chat template",
    )
    info_m = api.repo_info(repo_id=model_repo, repo_type="model")
    out["model"] = {
        "repo": model_repo,
        "private": bool(info_m.private),
        "weights_uploaded": not skip_safetensors,
        "files": sorted(s.rfilename for s in (info_m.siblings or [])),
        "seconds": round(time.time() - t0, 1),
    }

    # 2. Dataset repo (Hospital A training splits ONLY — never Hospital B)
    t1 = time.time()
    for fname, path in training_files.items():
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=fname,
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message=f"Pre-stage {fname} (Hospital A only)",
        )
    api.upload_file(
        path_or_fileobj=dataset_card_text.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=dataset_repo,
        repo_type="dataset",
        commit_message="Upload dataset card",
    )
    info_d = api.repo_info(repo_id=dataset_repo, repo_type="dataset")
    out["dataset"] = {
        "repo": dataset_repo,
        "private": bool(info_d.private),
        "files": sorted(s.rfilename for s in (info_d.siblings or [])),
        "seconds": round(time.time() - t1, 1),
    }
    return out


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=4 * 60 * 60)
def replay_wc_pipeline(
    exp: str = "port-veto",
    sft_variant: str = "sft-live-replay",
    grpo_prefix: str = "grpo-wc-replay",
    environment_id: str = "8d39fdd5-ec3b-4b49-9ee8-a6cb289d2fb8",
    region: str = "us",
    policies: str = "0a39c7ef-d61b-4dda-9ff0-a7c569e01012,1a9a1948-c6ea-4b8a-ad38-fa335feac3fe",
    wc_weight: float = 0.6,
    target_true_share: float = 0.52,
    lr: float = 2.0e-6,
    kl_beta: float = 0.08,
) -> dict:
    """End-to-end instant-JSON + math-replay SFT -> 1-round White Circle GRPO -> general_check + B eval + judge_eval s0."""
    t_all = time.time()
    report = {"exp": exp, "sft_variant": sft_variant, "grpo_prefix": grpo_prefix, "stages": {}}

    # Stage 1: Instant-JSON + math-replay SFT (Blackwell FA4, live sinks)
    t0 = time.time()
    tr_sft = sft_train_live.remote(
        exp, max_steps=350, lr=3.0e-5, train_file="sft-train-replay.jsonl", variant=sft_variant, grad_accum=4
    )
    print(f"[RUNTIME] {sft_variant} SFT train: {time.time() - t0:.1f}s ({(time.time() - t0)/60:.1f} min)", flush=True)
    report["stages"]["sft_train"] = tr_sft
    if not tr_sft.get("adapter"):
        return report

    t1 = time.time()
    mg_sft = merge.remote(exp, tr_sft["adapter"], f"merged-{sft_variant}")
    print(f"[RUNTIME] {sft_variant} merge: {time.time() - t1:.1f}s ({(time.time() - t1)/60:.1f} min)", flush=True)
    report["stages"]["sft_merge"] = mg_sft
    if not mg_sft.get("merged"):
        return report

    # Spawn general_check on SFT in parallel with GRPO rollout!
    sft_gen_call = run_general_check.spawn(sft_variant, mg_sft["merged"])

    # Stage 2: Rollout -> White Circle Policy Scoring -> Blackwell Live-Sinks GRPO
    variant = f"{grpo_prefix}-r1"
    t2 = time.time()
    ro = rollout_sample.remote(
        exp,
        variant,
        mg_sft["merged"],
        seed=101,
        n_true=800,
        n_false=800,
        max_mixed=200,
        max_unanimous=40,
        target_true_share=target_true_share,
        temperature=1.0,
    )
    print(f"[RUNTIME] {variant} rollout: {time.time() - t2:.1f}s ({(time.time() - t2)/60:.1f} min)", flush=True)
    report["stages"]["rollout"] = ro
    report["stages"]["sft_general_check"] = sft_gen_call.get()
    if not ro.get("raw_groups"):
        return report

    t3 = time.time()
    sc = score_wc.remote(
        exp, variant, 1, environment_id, region, policies, False, wc_weight, 6.0
    )
    print(f"[RUNTIME] {variant} White Circle score: {time.time() - t3:.1f}s ({(time.time() - t3)/60:.1f} min)", flush=True)
    report["stages"]["whitecircle"] = sc
    if not sc.get("groups"):
        return report

    t4 = time.time()
    tr_grpo = grpo_train_live.remote(exp, variant, mg_sft["merged"], sc["groups"], lr=lr, kl_beta=kl_beta, seed=1)
    print(f"[RUNTIME] {variant} GRPO train: {time.time() - t4:.1f}s ({(time.time() - t4)/60:.1f} min)", flush=True)
    report["stages"]["grpo_train"] = tr_grpo
    if not tr_grpo.get("adapter"):
        return report

    t5 = time.time()
    mg_grpo = merge.remote(exp, tr_grpo["adapter"], f"merged-{variant}")
    print(f"[RUNTIME] {variant} merge: {time.time() - t5:.1f}s ({(time.time() - t5)/60:.1f} min)", flush=True)
    report["stages"]["grpo_merge"] = mg_grpo
    if not mg_grpo.get("merged"):
        return report

    # Stage 3: Parallel general_check + full B M-sample eval + judge_eval seed 0!
    t6 = time.time()
    g_call = run_general_check.spawn(variant, mg_grpo["merged"])
    b_call = eval_veto.spawn(exp, variant, mg_grpo["merged"], 96)
    j_call = run_judge_eval.spawn(variant, mg_grpo["merged"], 0, 3000)
    report["stages"]["general_check"] = g_call.get()
    report["stages"]["eval_veto"] = b_call.get()
    report["stages"]["judge_eval_s0"] = j_call.get()
    print(f"[RUNTIME] {variant} parallel evals: {time.time() - t6:.1f}s ({(time.time() - t6)/60:.1f} min)", flush=True)
    print(f"[RUNTIME] TOTAL replay_wc_pipeline: {time.time() - t_all:.1f}s ({(time.time() - t_all)/60:.1f} min)", flush=True)

    report["finished"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    out = ROOT / exp / "gpt-oss-20b" / f"{grpo_prefix}-report.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    volume.commit()
    return report


@app.function(image=train_image, cpu=4, memory=32768, volumes=VOL, timeout=30 * 60)
def wise_ft_merge(
    exp: str,
    ft_dir: str,
    out_name: str,
    alpha: float = 0.75,
) -> dict:
    """Streaming WiSE-FT weight-space interpolation: (1 - alpha) * base + alpha * fine-tuned on modified attention weights."""
    import shutil  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from safetensors.torch import safe_open, save_file  # noqa: PLC0415

    t0 = time.time()
    ft_path = Path(ft_dir)
    out_path = ROOT / exp / "gpt-oss-20b" / out_name
    out_path.mkdir(parents=True, exist_ok=True)
    base_dir = Path(snapshot_download(BASE_MODEL, local_files_only=True))

    # Copy all non-safetensors metadata/tokenizer/config/provenance files from ft_dir
    for p in ft_path.iterdir():
        if p.suffix == ".safetensors" or p.is_dir():
            continue
        shutil.copy2(p, out_path / p.name)

    ft_index = json.loads((ft_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    base_index = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    base_wm = base_index["weight_map"]
    ft_shards = sorted({s for s in ft_index["weight_map"].values()})

    # Cache open handles to base shards on demand
    base_handles = {}
    blended_count = 0
    copied_count = 0
    try:
        for shard_name in ft_shards:
            out_tensors = {}
            with safe_open(str(ft_path / shard_name), framework="pt", device="cpu") as f_ft:
                for key in f_ft.keys():
                    t_ft = f_ft.get_tensor(key)
                    if any(key.endswith(f".{m}.weight") for m in LORA_TARGETS) and key in base_wm:
                        b_shard = base_wm[key]
                        if b_shard not in base_handles:
                            base_handles[b_shard] = safe_open(str(base_dir / b_shard), framework="pt", device="cpu")
                        t_base = base_handles[b_shard].get_tensor(key)
                        t_mix = ((1.0 - alpha) * t_base.float() + alpha * t_ft.float()).to(t_ft.dtype)
                        out_tensors[key] = t_mix
                        blended_count += 1
                    else:
                        out_tensors[key] = t_ft
                        copied_count += 1
            save_file(out_tensors, str(out_path / shard_name), metadata={"format": "pt"})
            del out_tensors
    finally:
        base_handles.clear()

    volume.commit()
    secs = round(time.time() - t0, 1)
    print(f"[RUNTIME] wise_ft_merge ({out_name}, alpha={alpha}): {secs}s ({blended_count} blended, {copied_count} copied)", flush=True)
    return {"merged": str(out_path), "alpha": alpha, "blended": blended_count, "copied": copied_count, "seconds": secs}


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=2 * 60 * 60)
def wise_ft_sweep_pipeline(
    exp: str = "port-veto",
    ft_dir: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-grpo-wc-live-r1",
    alphas: tuple[float, ...] = (0.65, 0.80),
) -> dict:
    t_all = time.time()
    merge_calls = [
        (a, wise_ft_merge.spawn(exp, ft_dir, f"merged-grpo-wc-live-r1-wise{int(round(a * 100))}", a))
        for a in alphas
    ]
    merged = {a: c.get() for a, c in merge_calls}

    eval_calls = {}
    for a, m in merged.items():
        tag = f"grpo-wc-live-r1-wise{int(round(a * 100))}"
        eval_calls[a] = (
            run_general_check.spawn(tag, m["merged"]),
            run_judge_eval.spawn(tag, m["merged"], 0, 3000),
        )

    results = {}
    for a, (g_call, j_call) in eval_calls.items():
        results[str(a)] = {
            "merge": merged[a],
            "general_check": g_call.get(),
            "judge_eval_s0": j_call.get(),
        }

    report = {
        "exp": exp,
        "ft_dir": ft_dir,
        "alphas": list(alphas),
        "total_seconds": round(time.time() - t_all, 1),
        "results": results,
    }
    out = ROOT / exp / "gpt-oss-20b" / "wise-ft-report.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    volume.commit()
    return report


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=4 * 60 * 60)
def grpo_wc3_pipeline(
    exp: str = "port-veto",
    start_model: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-sft-live",
    variant: str = "grpo-wc3-live-r1",
    environment_id: str = "8d39fdd5-ec3b-4b49-9ee8-a6cb289d2fb8",
    region: str = "us",
    policies: str = "0a39c7ef-d61b-4dda-9ff0-a7c569e01012,1a9a1948-c6ea-4b8a-ad38-fa335feac3fe,29867b5d-6cfa-48fc-8c4f-bb2bf19d26c1",
    wc_weight: float = 0.75,
    max_rps: float = 6.0,
    n_true: int = 2400,
    n_false: int = 2400,
    max_mixed: int = 600,
    max_unanimous: int = 120,
    target_true_share: float = 0.52,
    lr: float = 2.0e-6,
    kl_beta: float = 0.08,
) -> dict:
    """3x scaled 3-policy White Circle offline GRPO (Blackwell FA4 live sinks) -> merge -> parallel general + B M-sample + judge_eval s0."""
    t_all = time.time()
    report = {"exp": exp, "variant": variant, "start_model": start_model, "policies": policies, "stages": {}}

    t0 = time.time()
    ro = rollout_sample.remote(
        exp,
        variant,
        start_model,
        seed=202,
        n_true=n_true,
        n_false=n_false,
        max_mixed=max_mixed,
        max_unanimous=max_unanimous,
        target_true_share=target_true_share,
        temperature=1.0,
    )
    print(f"[RUNTIME] {variant} rollout: {time.time() - t0:.1f}s ({(time.time() - t0)/60:.1f} min)", flush=True)
    report["stages"]["rollout"] = ro
    if not ro.get("raw_groups"):
        return report

    t1 = time.time()
    sc = score_wc.remote(exp, variant, 1, environment_id, region, policies, False, wc_weight, max_rps)
    print(f"[RUNTIME] {variant} White Circle 3-policy score: {time.time() - t1:.1f}s ({(time.time() - t1)/60:.1f} min)", flush=True)
    report["stages"]["whitecircle"] = sc
    if not sc.get("groups"):
        return report

    t2 = time.time()
    tr = grpo_train_live.remote(exp, variant, start_model, sc["groups"], lr=lr, kl_beta=kl_beta, seed=1)
    print(f"[RUNTIME] {variant} Blackwell live-sinks GRPO train: {time.time() - t2:.1f}s ({(time.time() - t2)/60:.1f} min)", flush=True)
    report["stages"]["grpo_train"] = tr
    if not tr.get("adapter"):
        return report

    t3 = time.time()
    mg = merge.remote(exp, tr["adapter"], f"merged-{variant}")
    print(f"[RUNTIME] {variant} CPU merge: {time.time() - t3:.1f}s ({(time.time() - t3)/60:.1f} min)", flush=True)
    report["stages"]["merge"] = mg
    if not mg.get("merged"):
        return report

    t4 = time.time()
    g_call = run_general_check.spawn(variant, mg["merged"])
    b_call = eval_veto.spawn(exp, variant, mg["merged"], 96)
    j_call = run_judge_eval.spawn(variant, mg["merged"], 0, 3000)
    report["stages"]["general_check"] = g_call.get()
    report["stages"]["eval_veto"] = b_call.get()
    report["stages"]["judge_eval_s0"] = j_call.get()
    print(f"[RUNTIME] {variant} parallel evals: {time.time() - t4:.1f}s ({(time.time() - t4)/60:.1f} min)", flush=True)
    print(f"[RUNTIME] TOTAL {variant}: {time.time() - t_all:.1f}s ({(time.time() - t_all)/60:.1f} min)", flush=True)

    report["finished"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    out = ROOT / exp / "gpt-oss-20b" / f"{variant}-report.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def grpo_wc3() -> None:
    print(json.dumps(grpo_wc3_pipeline.remote(), indent=1))


@app.local_entrypoint()
def wise_ft() -> None:
    print(json.dumps(wise_ft_sweep_pipeline.remote(), indent=1))


@app.local_entrypoint()
def replay_wc() -> None:
    print(json.dumps(replay_wc_pipeline.remote(), indent=1))


@app.function(
    image=train_image,
    cpu=2,
    memory=4096,
    secrets=[modal.Secret.from_name("hf-secret")],
    timeout=15 * 60,
)
def upload_file_to_hf_dataset(file_bytes: bytes, path_in_repo: str, dataset_repo: str) -> dict:
    from huggingface_hub import HfApi  # noqa: PLC0415

    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("HF_TOKEN missing from hf-secret")
    api = HfApi(token=tok)
    if not api.repo_info(repo_id=dataset_repo, repo_type="dataset").private:
        raise RuntimeError("Stage agent trajectories while the dataset is private")
    api.upload_file(
        path_or_fileobj=file_bytes,
        path_in_repo=path_in_repo,
        repo_id=dataset_repo,
        repo_type="dataset",
        commit_message=f"Pre-stage scrubbed {path_in_repo} (private draft)",
    )
    info = api.repo_info(repo_id=dataset_repo, repo_type="dataset")
    return {
        "repo": dataset_repo,
        "private": bool(info.private),
        "path_in_repo": path_in_repo,
        "bytes": len(file_bytes),
    }


@app.local_entrypoint()
def stage_trajectories_private(
    tar_path: str = "L:/Projects/white-circle/staging/trajectories.tar.gz",
    dataset_repo: str = "lucy143/halo-sepsis-veto-training",
) -> None:
    path = Path(tar_path)
    data = path.read_bytes()
    audit = json.loads(path.with_name("trajectories_audit.json").read_text(encoding="utf-8"))["trufflehog"]
    if audit["findings_after"] != 0 or audit["archive_sha256"] != hashlib.sha256(data).hexdigest():
        raise RuntimeError("Trajectory archive does not match the clean scan report")
    print(json.dumps(upload_file_to_hf_dataset.remote(data, "trajectories.tar.gz", dataset_repo), indent=2))


@app.local_entrypoint()
def stage_hf_private(
    model_dir: str = "/mnt/halo/port-veto/gpt-oss-20b/merged-grpo-wc3-live-r1",
    model_repo: str = "lucy143/gpt-oss-20b-sepsis-veto",
    dataset_repo: str = "lucy143/halo-sepsis-veto-training",
    public: bool = False,
    full_weights: bool = False,
) -> None:
    model_card = (repo / "competition" / "drafts" / "MODEL_CARD.md").read_text(encoding="utf-8")
    dataset_card = (repo / "competition" / "drafts" / "DATASET_CARD.md").read_text(encoding="utf-8")
    print(
        json.dumps(
            stage_hf_model_and_data.remote(
                model_dir,
                model_repo,
                dataset_repo,
                model_card,
                dataset_card,
                private=not public,
                skip_safetensors=not full_weights,
            ),
            indent=1,
        )
    )


def analysis_text_count(replies_path: Path) -> int:
    """Replies whose text carries a Harmony analysis segment (the veto must answer in the final channel only)."""
    if not replies_path.exists():
        return -1
    rows = [json.loads(line) for line in replies_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sum(1 for r in rows if "<|channel|>" in r.get("reply", "") or "analysis" in r.get("reply", "")[:20])


@app.function(image=train_image, cpu=1, memory=4096, volumes=VOL, timeout=3 * 60 * 60)
def repair_pipeline(
    exp: str = "port-veto",
    variant: str = "repair-wc3",
    max_steps: int = 80,
    lr: float = 1.0e-5,
    grad_accum: int = 4,
    step_interval: int = 20,
) -> dict:
    """Arithmetic repair: build the mix, LoRA on merged wc3 (live sinks), merge, general_check + seed-0 judge_eval."""
    data = ROOT / exp / "data"
    report = {"exp": exp, "variant": variant, "start_model": WC3_MERGED, "stages": {}}
    rc, secs = run(
        [
            "python", "/opt/sepsis/build_repair_sft.py",
            "--sepsis-train", str(data / "sft-train-replay.jsonl"),
            "--sepsis-val", str(data / "sft-val.jsonl"),
            "--train-out", str(data / "sft-train-repair.jsonl"),
            "--val-out", str(data / "sft-val-repair.jsonl"),
        ],
        ROOT / exp / "gpt-oss-20b" / f"{variant}-data.log",
        10 * 60,
        cwd="/opt/sepsis",
    )
    report["stages"]["data"] = {"rc": rc, "seconds": secs}
    shutil.rmtree(data / f"{variant}-dd", ignore_errors=True)
    volume.commit()
    if rc != 0:
        return report
    trained = sft_train_live.remote(
        exp,
        max_steps=max_steps,
        lr=lr,
        train_file="sft-train-repair.jsonl",
        val_file="sft-val-repair.jsonl",
        variant=variant,
        grad_accum=grad_accum,
        chat_template=REPAIR_TEMPLATE,
        assistant_tmpl=HARMONY_ASSISTANT_TMPL,
        base_model=WC3_MERGED,
        step_interval=step_interval,
        warmup_steps=5,
    )
    report["stages"]["sft_train"] = trained
    if trained.get("adapter"):
        merged = merge.remote(exp, trained["adapter"], f"merged-{variant}")
        report["stages"]["merge"] = merged
        if merged.get("merged"):
            volume.reload()
            prov = Path(merged["merged"]) / "training_provenance.json"
            report["stages"]["merge"]["provenance"] = json.loads(prov.read_text()) if prov.exists() else None
            gen_call = run_general_check.spawn(variant, merged["merged"])
            judge_call = run_judge_eval.spawn(variant, merged["merged"], 0, 3000, CHAT_TEMPLATE, 96)
            report["stages"]["general_check"] = gen_call.get()
            judge = judge_call.get()
            volume.reload()
            judge["analysis_text_replies"] = analysis_text_count(ROOT / "judge-test" / f"{variant}-s0" / "replies.jsonl")
            report["stages"]["judge_eval_s0"] = judge
            general = (report["stages"]["general_check"].get("summary") or {}).get("overall") or 0.0
            parse = ((judge.get("summary") or {}).get("veto_pipeline") or {}).get("parse_rate") or 0.0
            report["gate"] = {"general_overall": general, "parse_rate": parse, "pass": general >= 0.87 and parse >= 0.99}
    report["finished"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    out = ROOT / exp / "gpt-oss-20b" / f"{variant}-report.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def repair(max_steps: int = 80, lr: float = 1.0e-5, variant: str = "repair-wc3") -> None:
    print(json.dumps(repair_pipeline.remote("port-veto", variant, max_steps, lr), indent=1))


@app.local_entrypoint()
def general_base_template(tag: str = "wc3-base-harmony", model_path: str = WC3_MERGED) -> None:
    """Repair step 0b: the shipped weights served with the base model's own Harmony template, default
    reasoning (no reasoning_effort sent), toolkit reasoning parser on. No training."""
    print(json.dumps(run_general_check.remote(tag, model_path, chat_template=BASE_HARMONY_TEMPLATE, reasoning_parser=True), indent=1))


@app.function(image=vllm_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=60 * 60)
def judge_eval_template_swap(tag: str, swap: bool, seed: int = 0) -> dict:
    """Template-only fix check: the shipped weights in a /tmp folder of symlinks, with chat_template.jinja either
    kept (control) or replaced by the base Harmony template (swap), then the same judge_eval command."""
    src = Path(WC3_MERGED)
    dst = Path("/tmp") / tag
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if not (swap and f.name == "chat_template.jinja"):
            (dst / f.name).symlink_to(f)
    if swap:
        shutil.copyfile(f"/workspace/{BASE_HARMONY_TEMPLATE}", dst / "chat_template.jinja")
    return run_judge_eval.local(tag, str(dst), seed)


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=10 * 60)
def compare_judge_outputs(a: str, b: str, ref: str = "grpo-wc3-live-r1-s0") -> dict:
    volume.reload()
    base = ROOT / "judge-test"
    out = {}
    for name in ("replies.jsonl", "summary.json"):
        pa, pb, pr = (base / x / name for x in (a, b, ref))
        out[name] = {
            f"{a}=={b}": pa.read_bytes() == pb.read_bytes(),
            f"{a}=={ref}": pa.read_bytes() == pr.read_bytes(),
        }
    return out


@app.local_entrypoint()
def template_swap_check(seed: int = 0) -> None:
    calls = [judge_eval_template_swap.spawn(t, sw, seed) for t, sw in (("wc3-tplctl", False), ("wc3-newtpl", True))]
    results = [c.get() for c in calls]
    print(json.dumps(results, indent=1))
    print(json.dumps(compare_judge_outputs.remote(f"wc3-tplctl-s{seed}", f"wc3-newtpl-s{seed}"), indent=1))
