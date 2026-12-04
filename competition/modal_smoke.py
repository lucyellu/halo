"""Halo smoke test on one Modal H100: `whitehalo doctor`, then the Qwen3-4B UltraChat LoRA example for a few steps.

    python -m modal run competition/modal_smoke.py --max-steps 10

The job runs the Halo 1.3.0 inside the image (not this checkout). The function timeout is the hard spend cap:
40 minutes of H100 at Modal's list price (about $3.95/h on Dec 4, 2026) is about $2.60.
"""

import json
import subprocess
import time
from pathlib import Path

import modal

TIMEOUT_S = 40 * 60

app = modal.App("halo-smoke-h100")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HF_HUB_ETAG_TIMEOUT": "60",
            "HF_HUB_DOWNLOAD_TIMEOUT": "120",
        }
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=TIMEOUT_S)
def smoke(max_steps: int) -> dict:
    import whitehalo as wh  # noqa: PLC0415 (exists only inside the Halo image)
    from huggingface_hub import snapshot_download  # noqa: PLC0415 (installed in the Halo image only)

    for subdir in ("hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    doctor = subprocess.run(["whitehalo", "doctor"], capture_output=True, text=True, check=False)
    print(doctor.stdout + doctor.stderr, flush=True)
    for attempt in range(5):  # unauthenticated Hub downloads drop connections; fetch the weights before the launch
        try:
            snapshot_download("Qwen/Qwen3-4B-Instruct-2507")
            break
        except Exception as e:  # noqa: BLE001
            print(f"model download attempt {attempt + 1} failed: {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    t1 = time.time()
    result = wh.sft(
        wh.example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        overrides=[
            wh.override("output_dir", "/mnt/halo/checkpoints/smoke-qwen3-4b-lora"),
            wh.override("report_to", "none"),
            wh.override("max_steps", max_steps),
            wh.override("save_strategy", "no"),
        ],
    )
    t2 = time.time()
    volume.commit()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, check=False).stdout.strip()  # fmt: skip
    return {"doctor_rc": doctor.returncode, "doctor_and_download_s": round(t1 - t0, 1), "sft_rc": result.returncode,
            "sft_s": round(t2 - t1, 1), "max_steps": max_steps, "gpu": gpu}  # fmt: skip


@app.local_entrypoint()
def main(max_steps: int = 10) -> None:
    start = time.time()
    report = smoke.remote(max_steps)
    report["wall_s_local"] = round(time.time() - start, 1)
    print(json.dumps(report))
    if report["sft_rc"] != 0:
        raise SystemExit(report["sft_rc"])
