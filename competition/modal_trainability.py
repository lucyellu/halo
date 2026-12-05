"""Trainability test (task D) and the XGBoost-score SFT (task F): one LoRA SFT recipe, one Modal H100 per model.

Per model, in parallel: vLLM eval of the base -> Halo 1.3.0 LoRA SFT (200 steps on A-train) -> streaming merge
(CPU) -> vLLM eval of the merged model. Every stage's timeout comes from a per-model budget, so the whole run stays
under the budget whatever fails; a failed stage is recorded and the pipeline moves on. An experiment is a folder on
the Volume: /<exp>/data holds sft-train.jsonl and the eval-*.jsonl sets, results go to /<exp>/results.json (plus logs
and per-chart outputs under /<exp>/<model>/).

    modal volume put halo-runs data/d-trainability /d/data
    MODAL_IMAGE_BUILDER_VERSION=2025.06 python -m modal run --detach competition/modal_trainability.py
    # task F: gpt-oss only, prompts with the XGBoost score line (competition/sepsis/xgb_values.py)
    modal volume put halo-runs data/f-fold/fold /f/data
    MODAL_IMAGE_BUILDER_VERSION=2025.06 python -m modal run --detach competition/modal_trainability.py         --exp f --models gpt-oss-20b --budget 6
"""

import json
import re
import subprocess
import time
from pathlib import Path

import modal

GPU_USD_H = 3.95 + 4 * 0.047 + 64 * 0.008  # H100 + 4 cores + 64 GiB (Modal list prices, Dec 2026)
CPU_USD_H = 4 * 0.047 + 32 * 0.008
EVAL_MAX_S, MERGE_MAX_S, TRAIN_MAX_S = 20 * 60, 30 * 60, 90 * 60
ROOT = Path("/mnt/halo")
HF_ENV = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HF_HUB_ETAG_TIMEOUT": "60",
    "HF_HUB_DOWNLOAD_TIMEOUT": "120",
}
MODELS = {
    "gpt-oss-20b": {
        # The BF16 mirror: the same weights as the MXFP4 release decoded, so base, trained and merged all serve as bf16.
        "hf": "unsloth/gpt-oss-20b-BF16",
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "yaml": {
            "chat_template": "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja",
            "force_chat_template": True,
            "assistant_message_template": "<|start|>assistant<|channel|>final<|message|>",
        },
        "eval_args": ["--chat-template", "/workspace/jinja-templates/gpt-oss/gpt-oss-multiturn.jinja"],
    },
    "nemotron-3.5-lightning": {
        "hf": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"],  # 6 attention + 23 Mamba layers
        "yaml": {"pad_token": "<unk>", "assistant_message_template": "<|im_start|>assistant\n"},
        "eval_args": ["--trust-remote-code", "--mamba-fp32"],
    },
}
RECIPE = {  # identical for both models: LoRA r=32 on the non-expert projections, experts and router frozen
    "conversation_field": "messages",
    "test_size": 0.02,
    "use_peft": True,
    "lora_r": 32,
    "lora_alpha": 64,
    "moe_balancing": "none",
    "packing": True,
    "max_length": 4096,
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True,
    "max_steps": 200,
    "learning_rate": 1.0e-4,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 10,
    "save_strategy": "steps",
    "save_steps": 50,
    "save_total_limit": 1,
    "save_only_model": True,
    "eval_strategy": "steps",
    "eval_steps": 100,
    "logging_steps": 5,
    "logging_first_step": True,
    "report_to": "none",
    "remove_unused_columns": False,
    "seed": 0,
}

# task I: the veto SFT, gentler than RECIPE (lower lr, about one epoch at most), stopped on its validation split
VETO_RECIPE = {"learning_rate": 3.0e-5, "max_steps": 300, "eval_steps": 20, "warmup_steps": 10}

app = modal.App("halo-trainability")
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
    )  # fmt: skip
)
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    # Modal finds the interpreter as `python`; the vLLM image ships only python3 on PATH.
    .run_commands(
        "ln -sf $(command -v python3) /usr/local/bin/python",
        # the Modal runtime imports its client's dependencies (grpclib, ...) from the image's own interpreter
        "python -m pip install -q 'modal==1.7.0' && python -c 'import vllm, grpclib; print(vllm.__version__)'",
    )
    .env(HF_ENV | {"HF_HUB_OFFLINE": "1"})
    .add_local_file(
        Path(__file__).resolve().parents[1] / "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja",
        "/workspace/jinja-templates/gpt-oss/gpt-oss-multiturn.jinja",
    )  # fmt: skip
    .add_local_file(sepsis / "reward.py", "/opt/sepsis/reward.py")
    .add_local_file(sepsis / "board.py", "/opt/sepsis/board.py")
    .add_local_file(sepsis / "eval_vllm.py", "/opt/sepsis/eval_vllm.py")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
VOL = {"/mnt/halo": volume}


def run(cmd, log, deadline_s, cwd="/workspace"):
    """Run cmd, appending output to log; kill it at the deadline. -> (returncode or 'timeout', seconds)."""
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


def tail(path, n=40):
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:] if path.exists() else []


@app.function(image=train_image, cpu=2, memory=8192, volumes=VOL, timeout=60 * 60)
def fetch(hf_id: str) -> dict:
    from huggingface_hub import snapshot_download  # noqa: PLC0415 (installed in the Halo image only)

    (Path("/mnt/halo") / "tmp").mkdir(parents=True, exist_ok=True)
    error = None
    for attempt in range(6):  # unauthenticated Hub downloads drop connections
        try:
            snapshot_download(hf_id, ignore_patterns=["original/*", "metal/*", "*.gguf", "*.pth"])
            error = None
            break
        except Exception as e:  # noqa: BLE001
            error = f"attempt {attempt + 1}: {e}"
            print(error, flush=True)
            time.sleep(15 * (attempt + 1))
    volume.commit()
    return {"model": hf_id, "error": error}


@app.function(image=vllm_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=EVAL_MAX_S)
def evaluate(exp: str, name: str, model_path: str, tag: str, deadline_s: float) -> dict:
    out = ROOT / exp / name / f"eval-{tag}"
    log = ROOT / exp / name / f"eval-{tag}.log"
    data = sorted(str(f) for f in (ROOT / exp / "data").glob("eval-*.jsonl"))
    cmd = ["python", "/opt/sepsis/eval_vllm.py", "--model", model_path, "--out", str(out), "--data", *data,
           *MODELS[name]["eval_args"]]  # fmt: skip
    rc, secs = run(cmd, log, deadline_s, cwd="/opt/sepsis")
    volume.commit()
    metrics = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() else None
    return {"rc": rc, "seconds": secs, "metrics": metrics, "log_tail": [] if metrics else tail(log)}


def eval_losses(text, eval_steps):
    """[(step, eval_loss)] from a training log; the i-th eval ran at step eval_steps * (i + 1)."""
    return [(eval_steps * (i + 1), float(x)) for i, x in enumerate(re.findall(r"'eval_loss': '?([\d.]+)", text))]


def run_until_plateau(cmd, log, deadline_s, patience, eval_steps, cwd="/workspace"):
    """run() that also stops the job once eval_loss has not improved for `patience` evals in a row."""
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"$ {' '.join(map(str, cmd))}\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd)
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
                    time.sleep(20)  # let the checkpoint of the last eval step finish writing
                    proc.kill()
                    proc.wait()
                    rc = "early_stop"
    return rc, round(time.time() - t0, 1)


@app.function(image=train_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=TRAIN_MAX_S)
def train(exp: str, name: str, deadline_s: float, recipe: dict | None = None, patience: int = 3) -> dict:
    """LoRA SFT on /<exp>/data/sft-train.jsonl. With an sft-val.jsonl beside it, that is the eval split, training stops
    once eval_loss plateaus for `patience` evals and the adapter returned is the checkpoint with the lowest eval_loss."""
    import yaml  # noqa: PLC0415 (installed in the Halo image only)
    from datasets import DatasetDict, load_dataset  # noqa: PLC0415 (installed in the Halo image only)

    spec = MODELS[name]
    work = ROOT / exp / name
    out_dir = work / "ckpt"
    data = ROOT / exp / "data"
    recipe = RECIPE | (recipe or {})
    dataset = str(data / "sft-train.jsonl")
    validated = (data / "sft-val.jsonl").exists()
    if validated:
        files = {"train": str(data / "sft-train.jsonl"), "test": str(data / "sft-val.jsonl")}
        DatasetDict(load_dataset("json", data_files=files)).save_to_disk(str(data / "sft-dd"))
        dataset = str(data / "sft-dd")
        recipe |= {"test_size": None, "save_steps": recipe["eval_steps"], "save_total_limit": None}
    config = {"model_name_or_path": spec["hf"], "dataset": [dataset], **recipe,
              **spec["yaml"], "lora_target_modules": spec["targets"], "output_dir": str(out_dir)}  # fmt: skip
    work.mkdir(parents=True, exist_ok=True)
    (work / "sft.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    log = work / "train.log"
    cmd = ["python", "scripts/training/sft.py", str(work / "sft.yaml")]
    if validated:
        rc, secs = run_until_plateau(cmd, log, deadline_s, patience, recipe["eval_steps"])
    else:
        rc, secs = run(cmd, log, deadline_s)
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    losses = [float(x) for x in re.findall(r"'loss': '?([\d.]+)", text)]
    steps = [int(x) for x in re.findall(rf"\b(\d+)/{recipe['max_steps']} \[", text)]
    runtime = re.findall(r"'train_runtime': '?([\d.]+)", text)
    adapters = sorted(out_dir.glob("checkpoint-*/adapter_model.safetensors"), key=lambda p: int(p.parent.name[11:]))
    adapter = str(out_dir) if (out_dir / "adapter_model.safetensors").exists() else (
        str(adapters[-1].parent) if adapters else None)  # fmt: skip
    evals = eval_losses(text, recipe["eval_steps"])
    if validated and evals:
        saved = {int(p.parent.name[11:]): str(p.parent) for p in adapters}
        scored = [(loss, step) for step, loss in evals if step in saved]
        adapter = saved[min(scored)[1]] if scored else adapter
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, check=False).stdout.strip()  # fmt: skip
    volume.commit()
    ok = rc in (0, "early_stop")
    return {"rc": rc, "seconds": secs, "gpu": gpu, "adapter": adapter, "steps_done": max(steps, default=0),
            "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
            "eval_losses": evals, "train_runtime_s": float(runtime[-1]) if runtime else None,
            "log_tail": [] if ok else tail(log)}  # fmt: skip


@app.function(image=train_image, cpu=4, memory=32768, volumes=VOL, timeout=MERGE_MAX_S)
def merge(exp: str, name: str, adapter: str, deadline_s: float) -> dict:
    out = ROOT / exp / name / "merged"
    log = ROOT / exp / name / "merge.log"
    cmd = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter, "--output_dir",
           str(out), "--streaming"]  # fmt: skip
    rc, secs = run(cmd, log, deadline_s)
    volume.commit()
    return {
        "rc": rc,
        "seconds": secs,
        "merged": str(out) if rc == 0 else None,
        "log_tail": [] if rc == 0 else tail(log),
    }


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=6 * 60 * 60)
def pipeline(exp: str, name: str, budget: float, eval_base: bool = True, recipe: dict | None = None) -> dict:
    """eval base -> train -> merge -> eval trained, each stage's timeout cut to what the budget has left."""
    spent, report = 0.0, {"model": name, "hf": MODELS[name]["hf"], "budget_usd": budget, "stages": {}}

    def stage(key, fn, rate, max_s, reserve, *args, **kwargs):
        nonlocal spent
        allowed = min(max_s, (budget - spent - reserve) / rate * 3600)
        if allowed < 5 * 60:
            report["stages"][key] = {"skipped": f"budget: ${budget - spent:.2f} left, ${reserve:.2f} reserved"}
            return None
        t0 = time.time()
        try:
            result = fn.with_options(timeout=int(allowed)).remote(exp, name, *args, allowed - 240, **kwargs)
        except Exception as e:  # noqa: BLE001 (a timeout or crash is recorded, the pipeline goes on)
            result = {"error": f"{type(e).__name__}: {e}"}
        secs = time.time() - t0
        spent += secs / 3600 * rate
        result["billed_estimate_usd"] = round(secs / 3600 * rate, 3)
        report["stages"][key] = result
        report["spent_estimate_usd"] = round(spent, 3)
        (ROOT / exp / name).mkdir(parents=True, exist_ok=True)
        (ROOT / exp / name / "report.json").write_text(json.dumps(report, indent=1))
        volume.commit()
        return result

    eval_reserve = EVAL_MAX_S / 3600 * GPU_USD_H
    if eval_base:
        stage("eval_base", evaluate, GPU_USD_H, EVAL_MAX_S, 0.0, MODELS[name]["hf"], "base")
    reserve = MERGE_MAX_S / 3600 * CPU_USD_H + eval_reserve
    trained = stage("train", train, GPU_USD_H, TRAIN_MAX_S, reserve, recipe=recipe)
    if trained and trained.get("adapter"):
        merged = stage("merge", merge, CPU_USD_H, MERGE_MAX_S, eval_reserve, trained["adapter"])
        if merged and merged.get("merged"):
            stage("eval_trained", evaluate, GPU_USD_H, EVAL_MAX_S, 0.0, merged["merged"], "trained")
    return report


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=7 * 60 * 60)
def run_all(exp: str, models: list[str], budget: float) -> dict:
    fetched = [c.get() for c in [fetch.spawn(MODELS[name]["hf"]) for name in models]]
    calls = [pipeline.spawn(exp, name, budget / len(models)) for name in models]
    reports = [c.get() for c in calls]
    results = {"fetch": fetched, "models": reports, "finished": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
               "spent_estimate_usd": round(sum(r.get("spent_estimate_usd", 0) for r in reports), 3)}  # fmt: skip
    (ROOT / exp / "results.json").write_text(json.dumps(results, indent=1))
    volume.commit()
    return results


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=7 * 60 * 60)
def veto_all(budget: float) -> dict:
    """Tasks H and I. H: the veto prompt (/h/data/eval-veto-B.jsonl) on gpt-oss base and the task-F SFT model.
    I: SFT for the veto task (/i/data, validation split, early stop), merged, scored on the same prompts."""
    name = "gpt-oss-20b"
    deadline = EVAL_MAX_S - 240
    h_calls = {tag: evaluate.spawn("h", name, path, tag, deadline)
               for tag, path in (("base", MODELS[name]["hf"]), ("f-trained", str(ROOT / "f" / name / "merged")))}
    i_report = pipeline.remote("i", name, budget - 2 * EVAL_MAX_S / 3600 * GPU_USD_H, eval_base=False, recipe=VETO_RECIPE)
    h = {}
    for tag, call in h_calls.items():
        try:
            h[tag] = call.get()
        except Exception as e:  # noqa: BLE001 (a failed eval is recorded)
            h[tag] = {"error": f"{type(e).__name__}: {e}"}
    finished = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    results = {"h": h, "i": i_report, "finished": finished}
    for exp, part in (("h", {"evals": h}), ("i", i_report)):
        (ROOT / exp / "results.json").write_text(json.dumps(part | {"finished": finished}, indent=1))
    volume.commit()
    return results


@app.local_entrypoint()
def veto(budget: float = 6.0) -> None:
    """Tasks H + I (SFT): modal run --detach competition/modal_trainability.py::veto --budget 6"""
    print(json.dumps(veto_all.remote(budget), indent=1))


@app.local_entrypoint()
def main(exp: str = "d", models: str = ",".join(MODELS), budget: float = 14.0) -> None:
    """budget: USD for all models together (task D's hard stop was $15)."""
    print(json.dumps(run_all.remote(exp, models.split(","), budget), indent=1))
