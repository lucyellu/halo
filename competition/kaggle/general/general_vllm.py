"""Kaggle GPU kernel (task D, c): eval/general_check.py on base models served by vLLM on Kaggle's GPUs.

Kaggle offers T4 x2 (2 x 16 GB, Turing SM75: no bf16) or one P100. Each model is tried and any failure is
recorded in /kaggle/working/general_results.json rather than stopping the kernel.
Nemotron 3.5 Lightning (63 GB in bf16) cannot fit in 32 GB, so only its size check is recorded.
"""

import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

WORK = "/kaggle/working"
CHECK = glob.glob("/kaggle/input/**/general_check.py", recursive=True)[0]
MODELS = {
    "gpt-oss-20b": ["openai/gpt-oss-20b", "--tensor-parallel-size", "2", "--max-model-len", "4096"],
}
results = {"skipped": {"nemotron-3.5-lightning": "63 GB of bf16 weights; Kaggle's largest GPU option is 2 x 16 GB"}}
log = open(f"{WORK}/pip.log", "w")
rc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], stdout=log, stderr=subprocess.STDOUT).returncode
results["pip_install_vllm_rc"] = rc
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
results["gpus"] = smi.stdout.strip()
for name, args in MODELS.items():
    out = {}
    server_log = open(f"{WORK}/vllm-{name}.log", "w")
    server = subprocess.Popen(["vllm", "serve", *args, "--served-model-name", name, "--port", "8000"],
                              stdout=server_log, stderr=subprocess.STDOUT)
    t0, up = time.time(), False
    while time.time() - t0 < 1800 and server.poll() is None:
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            up = True
            break
        except Exception:
            time.sleep(10)
    out["server_up"], out["startup_s"] = up, round(time.time() - t0)
    if up:
        r = subprocess.run([sys.executable, CHECK, "--model", name, "--base-url", "http://localhost:8000/v1",
                            "--out", f"{WORK}/general-{name}"], capture_output=True, text=True)
        out["rc"] = r.returncode
        summary = f"{WORK}/general-{name}/summary.json"
        out["summary"] = json.load(open(summary)) if os.path.exists(summary) else r.stderr[-3000:]
    else:
        server_log.flush()
        out["server_log_tail"] = open(f"{WORK}/vllm-{name}.log").read()[-4000:]
    server.terminate()
    results[name] = out
    print(name, json.dumps(out)[:3000], flush=True)
json.dump(results, open(f"{WORK}/general_results.json", "w"), indent=1)
