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
    MODAL_IMAGE_BUILDER_VERSION=2025.06 python -m modal run --detach competition/modal_trainability.py \
        --exp f --models gpt-oss-20b --budget 6
    # tasks H + I: the veto prompt and the veto SFT (competition/sepsis/veto_data.py), then GRPO on the veto task
    MODAL_IMAGE_BUILDER_VERSION=2025.06 python -m modal run --detach competition/modal_trainability.py::veto
    MODAL_IMAGE_BUILDER_VERSION=2025.06 python -m modal run --detach competition/modal_trainability.py::veto_grpo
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
# task I: offline GRPO (one round: rollouts of the veto SFT model, scored with v6) on the same LoRA layout
GRPO_RECIPE = {
    "use_peft": True,
    "lora_r": 32,
    "lora_alpha": 64,
    "moe_balancing": "none",
    "loss_type": "dapo",
    "advantage_method": "z_norm",
    # without an anchor the fixed rollouts' negative rows were pushed down without limit (per-token log-prob -0.6 -> -14)
    # and the model lost its JSON format; the KL to the SFT base and a floor on negative rows hold it near the SFT model
    "kl_beta": 0.05,
    "min_log_prob": -1.0,
    "drop_degenerate_groups": True,
    "use_chunked_grpo_logprobs": True,
    "max_prompt_length": 6144,  # the default 512 would left-truncate the chart and its system prompt away
    "max_completion_length": 256,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 16,
    "gradient_checkpointing": True,
    "num_train_epochs": 1.0,
    "learning_rate": 5.0e-6,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 5,
    "save_strategy": "steps",
    "save_steps": 25,
    "save_only_model": True,
    "logging_steps": 5,
    "logging_first_step": True,
    "report_to": "none",
    "remove_unused_columns": False,
    "seed": 0,
}
# A-train holds 14,847 non-septic and 1,422 septic charts, so v6 weighs a septic chart 10.4x; a wrong veto there also
# moves utility by 2.5 (alarm 1 vs miss -1.5) against 2 for a right veto (hold 1 vs false alarm -1): 13x per chart.
KEEP_NON_SEPTIC = 1 / 13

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
    .add_local_file(sepsis / "rollout_vllm.py", "/opt/sepsis/rollout_vllm.py")
    .add_local_file(sepsis / "veto_vllm.py", "/opt/sepsis/veto_vllm.py")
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


def find_adapters(out_dir):
    """{step: checkpoint dir} of the adapters saved under out_dir, plus the final adapter (key -1) if written."""
    found = {int(p.parent.name[11:]): str(p.parent) for p in out_dir.glob("checkpoint-*/adapter_model.safetensors")}
    if (out_dir / "adapter_model.safetensors").exists():
        found[-1] = str(out_dir)
    return found


def latest_adapter(found):
    return found[-1] if -1 in found else (found[max(found)] if found else None)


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
    saved = find_adapters(out_dir)
    adapter = latest_adapter(saved)
    evals = eval_losses(text, recipe["eval_steps"])
    if validated and evals:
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
def merge(exp: str, name: str, adapter: str, deadline_s: float, out_name: str = "merged") -> dict:
    out = ROOT / exp / name / out_name
    log = ROOT / exp / name / f"{out_name}.log"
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


class Ledger:
    """Runs remote stages under one budget: each stage's timeout is cut to what the budget has left after `reserve`
    (kept for the stages after it), and the report is rewritten to <exp>/<name>/<report> after every stage."""

    def __init__(self, exp, name, budget, report="report.json"):
        self.exp, self.name, self.budget, self.spent = exp, name, budget, 0.0
        self.path = ROOT / exp / name / report
        self.report = {"model": name, "hf": MODELS[name]["hf"], "budget_usd": budget, "stages": {}}

    def stage(self, key, fn, rate, max_s, reserve, *args, **kwargs):
        allowed = min(max_s, (self.budget - self.spent - reserve) / rate * 3600)
        if allowed < 5 * 60:
            left = self.budget - self.spent
            self.report["stages"][key] = {"skipped": f"budget: ${left:.2f} left, ${reserve:.2f} reserved"}
            return None
        t0 = time.time()
        try:
            result = fn.with_options(timeout=int(allowed)).remote(self.exp, self.name, *args, allowed - 240, **kwargs)
        except Exception as e:  # noqa: BLE001 (a timeout or crash is recorded, the run goes on)
            result = {"error": f"{type(e).__name__}: {e}"}
        cost = (time.time() - t0) / 3600 * rate
        self.spent += cost
        result["billed_estimate_usd"] = round(cost, 3)
        self.report["stages"][key] = result
        self.report["spent_estimate_usd"] = round(self.spent, 3)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.report, indent=1))
        volume.commit()
        return result


EVAL_RESERVE = EVAL_MAX_S / 3600 * GPU_USD_H
MERGE_RESERVE = MERGE_MAX_S / 3600 * CPU_USD_H


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=6 * 60 * 60)
def pipeline(exp: str, name: str, budget: float, eval_base: bool = True, recipe: dict | None = None) -> dict:
    """eval base -> train -> merge -> eval trained, each stage's timeout cut to what the budget has left."""
    ledger = Ledger(exp, name, budget)
    if eval_base:
        ledger.stage("eval_base", evaluate, GPU_USD_H, EVAL_MAX_S, 0.0, MODELS[name]["hf"], "base")
    trained = ledger.stage("train", train, GPU_USD_H, TRAIN_MAX_S, MERGE_RESERVE + EVAL_RESERVE, recipe=recipe)
    if trained and trained.get("adapter"):
        merged = ledger.stage("merge", merge, CPU_USD_H, MERGE_MAX_S, EVAL_RESERVE, trained["adapter"])
        if merged and merged.get("merged"):
            ledger.stage("eval_trained", evaluate, GPU_USD_H, EVAL_MAX_S, 0.0, merged["merged"], "trained")
    return ledger.report


@app.function(image=vllm_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=EVAL_MAX_S)
def rollout(exp: str, name: str, model_path: str, deadline_s: float, keep_non_septic: float = 1.0) -> dict:
    """Sample 8 answers per /<exp>/data/grpo-prompts.jsonl chart, score them with v6 -> /<exp>/<name>/grpo/groups.jsonl."""
    out = ROOT / exp / name / "grpo" / "groups.jsonl"
    log = ROOT / exp / name / "grpo" / "rollout.log"
    cmd = ["python", "/opt/sepsis/rollout_vllm.py", "--model", model_path, "--prompts",
           str(ROOT / exp / "data" / "grpo-prompts.jsonl"), "--out", str(out), "--max-groups", "2000",
           "--keep-non-septic", str(keep_non_septic), *MODELS[name]["eval_args"]]  # fmt: skip
    rc, secs = run(cmd, log, deadline_s, cwd="/opt/sepsis")
    volume.commit()
    stats = Path(f"{out}.stats.json")
    ok = rc == 0 and stats.exists()
    return {"rc": rc, "seconds": secs, "groups": str(out) if ok else None,
            "stats": json.loads(stats.read_text()) if ok else None, "log_tail": [] if ok else tail(log)}  # fmt: skip


@app.function(image=train_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=TRAIN_MAX_S)
def grpo_train(exp: str, name: str, base: str, groups: str, deadline_s: float, variant: str = "grpo") -> dict:
    """Halo offline GRPO, LoRA on `base` (a merged model dir) over the rollout groups, into /<exp>/<name>/<variant>/."""
    import yaml  # noqa: PLC0415 (installed in the Halo image only)

    work = ROOT / exp / name / variant
    out_dir = work / "ckpt"
    config = {"model_name_or_path": base, "dataset": [groups], **GRPO_RECIPE,
              "chat_template": MODELS[name]["yaml"]["chat_template"], "force_chat_template": True,
              "lora_target_modules": MODELS[name]["targets"], "output_dir": str(out_dir)}  # fmt: skip
    work.mkdir(parents=True, exist_ok=True)
    (work / "grpo.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    log = work / "train.log"
    rc, secs = run(["python", "scripts/training/grpo/offline.py", str(work / "grpo.yaml")], log, deadline_s)
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    losses = [float(x) for x in re.findall(r"'loss': '?(-?[\d.e-]+)", text)]
    runtime = re.findall(r"'train_runtime': '?([\d.]+)", text)
    # a failed run hands nothing on: a checkpoint left in out_dir by an earlier run is not this run's adapter
    adapter = latest_adapter(find_adapters(out_dir)) if rc == 0 else None
    volume.commit()
    return {"rc": rc, "seconds": secs, "adapter": adapter, "losses": losses,
            "train_runtime_s": float(runtime[-1]) if runtime else None,
            "log_tail": [] if rc == 0 else tail(log, 60)}  # fmt: skip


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
    h_calls = {
        tag: evaluate.spawn("h", name, path, tag, deadline)
        for tag, path in (("base", MODELS[name]["hf"]), ("f-trained", str(ROOT / "f" / name / "merged")))
    }
    i_report = pipeline.remote(
        "i", name, budget - 2 * EVAL_MAX_S / 3600 * GPU_USD_H, eval_base=False, recipe=VETO_RECIPE
    )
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


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=6 * 60 * 60)
def veto_grpo_all(budget: float, variant: str = "grpo") -> dict:
    """Task I, GRPO: rollouts of the veto SFT model (/i/<name>/merged) -> offline GRPO -> merge -> eval on eval-veto-B.
    A run reuses /i/<name>/grpo/groups.jsonl when it exists (one round of rollouts); `variant` names its outputs."""
    name = "gpt-oss-20b"
    ledger = Ledger("i", name, budget, report=f"{variant}-report.json")
    groups = ROOT / "i" / name / "grpo" / "groups.jsonl"
    if groups.exists():
        ledger.report["stages"]["rollout"] = {"reused": str(groups)}
        sampled = {"groups": str(groups)}
    else:
        after_rollout = TRAIN_MAX_S / 3600 * GPU_USD_H * 0.5 + MERGE_RESERVE + EVAL_RESERVE
        sampled = ledger.stage("rollout", rollout, GPU_USD_H, EVAL_MAX_S, after_rollout,
                               str(ROOT / "i" / name / "merged"), keep_non_septic=KEEP_NON_SEPTIC)  # fmt: skip
    if sampled and sampled.get("groups"):
        trained = ledger.stage("grpo", grpo_train, GPU_USD_H, TRAIN_MAX_S, MERGE_RESERVE + EVAL_RESERVE,
                               str(ROOT / "i" / name / "merged"), sampled["groups"], variant=variant)  # fmt: skip
        if trained and trained.get("adapter"):
            merged = ledger.stage("merge", merge, CPU_USD_H, MERGE_MAX_S, EVAL_RESERVE, trained["adapter"],
                                  out_name=f"merged-{variant}")  # fmt: skip
            if merged and merged.get("merged"):
                ledger.stage(f"eval_{variant}", evaluate, GPU_USD_H, EVAL_MAX_S, 0.0, merged["merged"], variant)
    ledger.report["finished"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    ledger.path.write_text(json.dumps(ledger.report, indent=1))
    volume.commit()
    return ledger.report


# task J/K: veto replies and P(veto) per model; the timeout is each model's hard stop (2 x 45 min of H100, about $7.3)
REPLAY_MAX_S = 45 * 60
REPLAY_MODELS = {"sft": "/mnt/halo/i/gpt-oss-20b/merged", "grpo": "/mnt/halo/i/gpt-oss-20b/merged-grpo3"}


@app.function(image=vllm_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=REPLAY_MAX_S)
def veto_scores(tag: str, model_path: str) -> dict:
    """/j/data/{sft-val,eval-veto-B,replay-prompts}.jsonl through veto_vllm.py -> /j/<tag>/{a-val,b-snap,replay}.jsonl."""
    data = ROOT / "j" / "data"
    out = ROOT / "j" / tag
    log = ROOT / "j" / f"{tag}.log"
    cmd = ["python", "/opt/sepsis/veto_vllm.py", "--model", model_path, "--out", str(out), "--data",
           f"a-val={data / 'sft-val.jsonl'}", f"b-snap={data / 'eval-veto-B.jsonl'}",
           f"replay={data / 'replay-prompts.jsonl'}", *MODELS["gpt-oss-20b"]["eval_args"]]  # fmt: skip
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd="/opt/sepsis")
        while proc.poll() is None:  # commit as chunks land, so the 45-minute stop keeps the work done
            time.sleep(60)
            volume.commit()
    volume.commit()
    return {"tag": tag, "rc": proc.returncode, "seconds": round(time.time() - t0, 1), "log_tail": tail(log, 15)}


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=2 * 60 * 60)
def replay_all() -> list:
    calls = [veto_scores.spawn(tag, path) for tag, path in REPLAY_MODELS.items()]
    results = []
    for c in calls:
        try:
            results.append(c.get())
        except Exception as e:  # noqa: BLE001 (a timeout is recorded; the chunks written so far stay on the volume)
            results.append({"error": f"{type(e).__name__}: {e}"})
    (ROOT / "j" / "results.json").write_text(json.dumps(results, indent=1))
    volume.commit()
    return results


# task M: hourly answers on the official-utility B sample; each timeout is that run's hard stop
# (2 x 45 min + 2 x 20 min of H100, about $10 at most)
M_RUNS = {  # tag: (model, prompt set, hard stop in s)
    "base": (MODELS["gpt-oss-20b"]["hf"], "llm", 45 * 60),
    "d": ("/mnt/halo/d/gpt-oss-20b/merged", "llm", 45 * 60),
    "sft": (REPLAY_MODELS["sft"], "veto", 20 * 60),
    "grpo": (REPLAY_MODELS["grpo"], "veto", 20 * 60),
    # units: LLM alone with "this unit's usual sepsis rate is about X%" (X = 3, 6, 12) on a 600-patient subset
    "base-rate": (MODELS["gpt-oss-20b"]["hf"], "rate", 30 * 60),
    "d-rate": ("/mnt/halo/d/gpt-oss-20b/merged", "rate", 30 * 60),
}


@app.function(image=vllm_image, gpu="H100", cpu=4, memory=65536, volumes=VOL, timeout=45 * 60)
def m_scores(tag: str) -> dict:
    """/m/data/<set>-prompts.jsonl through veto_vllm.py (first decision token only) -> /m/<tag>/hours.jsonl."""
    model_path, prompts, max_s = M_RUNS[tag]
    out = ROOT / "m" / tag
    log = ROOT / "m" / f"{tag}.log"
    cmd = ["python", "/opt/sepsis/veto_vllm.py", "--model", model_path, "--out", str(out), "--max-tokens", "4",
           "--data", f"hours={ROOT / 'm' / 'data' / f'{prompts}-prompts.jsonl'}",
           *MODELS["gpt-oss-20b"]["eval_args"]]  # fmt: skip
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd="/opt/sepsis")
        while proc.poll() is None and time.time() - t0 < max_s - 90:
            time.sleep(60)
            volume.commit()
        if proc.poll() is None:
            proc.kill()
    volume.commit()
    return {"tag": tag, "rc": proc.returncode, "seconds": round(time.time() - t0, 1), "log_tail": tail(log, 5)}


@app.function(image=train_image, cpu=1, memory=2048, volumes=VOL, timeout=2 * 60 * 60)
def m_all(tags: list) -> list:
    calls = [m_scores.spawn(tag) for tag in tags]
    results = []
    for c in calls:
        try:
            results.append(c.get())
        except Exception as e:  # noqa: BLE001 (chunks written before a stop stay on the volume)
            results.append({"error": f"{type(e).__name__}: {e}"})
    (ROOT / "m" / f"results-{'+'.join(tags)}.json").write_text(json.dumps(results, indent=1))
    volume.commit()
    return results


@app.local_entrypoint()
def official(tags: str = "base,d,sft,grpo") -> None:
    """Task M: modal run --detach competition/modal_trainability.py::official [--tags base-rate,d-rate]"""
    print(json.dumps(m_all.remote(tags.split(",")), indent=1))


@app.local_entrypoint()
def replay() -> None:
    """Tasks J + K: modal run --detach competition/modal_trainability.py::replay"""
    print(json.dumps(replay_all.remote(), indent=1))


@app.local_entrypoint()
def veto_grpo(budget: float = 6.0, variant: str = "grpo") -> None:
    """Task I, GRPO: modal run --detach competition/modal_trainability.py::veto_grpo --budget 6 --variant grpo2"""
    print(json.dumps(veto_grpo_all.remote(budget, variant), indent=1))


@app.local_entrypoint()
def veto(budget: float = 6.0) -> None:
    """Tasks H + I (SFT): modal run --detach competition/modal_trainability.py::veto --budget 6"""
    print(json.dumps(veto_all.remote(budget), indent=1))


@app.local_entrypoint()
def main(exp: str = "d", models: str = ",".join(MODELS), budget: float = 14.0) -> None:
    """budget: USD for all models together (task D's hard stop was $15)."""
    print(json.dumps(run_all.remote(exp, models.split(","), budget), indent=1))
