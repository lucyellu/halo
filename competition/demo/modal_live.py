"""Live inference for the demo app: the GRPO wc3 sepsis-veto checkpoint behind a key-checked gateway on Modal.

Two functions, so unauthenticated or over-budget traffic never boots a GPU:

  gateway (CPU, always cheap)    POST /v1/veto     {"messages": [...]} or {"prompt": "<rendered text>"}
                                 POST /v1/wake     start the GPU container in the background, return at once
                                 GET  /v1/status   {"state": "cold|warming|warm", "spent_usd", "cap_usd"}
  Model   (H100, max 1 container) vLLM on localhost, the same /v1/completions + PREFIX path as judge_eval.run_openai_veto

Every gateway route needs `Authorization: Bearer <LIVE_API_KEY>` (Modal secret "halo-live-key").
Spend cap: the GPU container adds its own wall-clock cost to a modal.Dict every 15 s from the moment it starts
(cold start included). Once the tally reaches CAP_USD the gateway refuses /v1/veto and /v1/wake, and a running
container shuts itself down. The tally is an estimate at Modal's list price; `modal billing report` is the truth.

  modal deploy competition/demo/modal_live.py
  modal run competition/demo/modal_live.py::status          # spend so far
  modal run competition/demo/modal_live.py::reset_budget    # only if the user raises/re-arms the cap
"""

import json
import math
import os
import subprocess
import threading
import time
import urllib.request

import modal

APP_NAME = "halo-live-demo"
MODEL_PATH = "/mnt/halo/port-veto/gpt-oss-20b/merged-grpo-wc3-live-r1"
SERVED_NAME = "gpt-oss-20b-sepsis-veto-wc3"
CAP_USD = 5.0
# Modal list price per hour: H100 + 4 vCPU (2 physical cores x $0.047) + 32 GiB x $0.008. Rounded up.
GPU_USD_PER_HOUR = 3.95 + 4 * 0.047 + 32 * 0.008 + 0.05
TICK_S = 15
SCALEDOWN_S = 120

PREFIX = '{"decision": "'
SYSTEM_START = "You are the ICU physician covering this patient right now"
MAX_PROMPT_CHARS = 12_000
TAU = 0.5

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", version=2)
budget = modal.Dict.from_name("halo-live-budget", create_if_missing=True)
secret = modal.Secret.from_name("halo-live-key")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python", "python -m pip install -q 'modal==1.7.0'")
    .env({"HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"})
)
gateway_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]==0.115.12")
with gateway_image.imports():
    import hmac

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware


def spent() -> float:
    return float(budget.get("spent_usd", 0.0))


# --------------------------------------------------------------------------- prompt helpers (mirror judge_eval)


def render_prompt_text(messages: list[dict]) -> str:
    """judge_eval.render_prompt_text for jinja-templates/gpt-oss/gpt-oss-multiturn.jinja (pure string, no tokenizer)."""
    parts = [f"<|start|>{m['role']}<|message|>{m['content']}<|end|>" for m in messages if m["role"] in ("system", "user")]
    parts.append("<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>")
    return "".join(parts)


def p_veto_from_top(top: dict) -> float | None:
    """judge_eval.p_veto_from_logprobs on the OpenAI completions top_logprobs dict of the first generated token."""
    hold = alarm = 0.0
    for tok, lp in top.items():
        word = str(tok).strip()
        if word and "hold".startswith(word):
            hold += math.exp(float(lp))
        elif word and "alarm".startswith(word):
            alarm += math.exp(float(lp))
    return hold / (hold + alarm) if hold + alarm else None


def parse_reply(reply: str) -> tuple[bool, str | None, str | None]:
    """reward.parse for the {"decision": ..., "reason": ...} format -> (ok, decision, reason)."""
    try:
        obj = json.loads(reply[reply.index("{") : reply.rindex("}") + 1])
    except ValueError:
        return False, None, None
    if not isinstance(obj, dict):
        return False, None, None
    decision = str(obj.get("decision", "")).lower().strip()
    return decision in ("alarm", "hold"), decision or None, obj.get("reason")


# --------------------------------------------------------------------------- GPU model


@app.cls(
    image=vllm_image,
    gpu="H100",
    cpu=4,
    memory=32768,
    volumes={"/mnt/halo": volume},
    max_containers=1,
    scaledown_window=SCALEDOWN_S,
    timeout=10 * 60,
    startup_timeout=15 * 60,
)
@modal.concurrent(max_inputs=16)
class Model:
    @modal.enter()
    def start(self) -> None:
        if spent() >= CAP_USD:
            raise RuntimeError(f"live-demo budget exhausted (${spent():.2f} >= ${CAP_USD:.2f})")
        budget["state"] = "warming"
        self._stop = threading.Event()
        threading.Thread(target=self._meter, daemon=True).start()
        self.proc = subprocess.Popen(
            [
                "vllm", "serve", MODEL_PATH,
                "--served-model-name", SERVED_NAME,
                "--host", "127.0.0.1", "--port", "8000",
                "--max-model-len", "8192",
                "--gpu-memory-utilization", "0.9",
                "--max-num-seqs", "16",
            ]
        )  # fmt: skip
        t0 = time.time()
        while time.time() - t0 < 14 * 60:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm exited with {self.proc.returncode}")
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5).read()
                break
            except Exception:
                time.sleep(3)
        else:
            raise RuntimeError("vllm did not come up in 14 min")
        budget["state"] = "warm"
        budget["warm_since"] = time.time()

    def _meter(self) -> None:
        last = time.time()
        while not self._stop.wait(TICK_S):
            now = time.time()
            total = spent() + (now - last) * GPU_USD_PER_HOUR / 3600
            budget["spent_usd"] = total
            budget["heartbeat"] = now
            last = now
            if total >= CAP_USD:
                budget["state"] = "cold"
                os._exit(0)  # hard stop: Modal tears the container down

    @modal.exit()
    def stop(self) -> None:
        self._stop.set()
        budget["state"] = "cold"
        if getattr(self, "proc", None):
            self.proc.terminate()

    @modal.method()
    def ping(self) -> str:
        return "warm"

    @modal.method()
    def complete(self, prompt: str, seed: int = 0) -> dict:
        body = {
            "model": SERVED_NAME,
            "prompt": prompt,
            "temperature": 0.0,
            "seed": seed,
            "max_tokens": 96,
            "logprobs": 20,
        }
        req = urllib.request.Request(
            "http://127.0.0.1:8000/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.load(resp)
        choice = data["choices"][0]
        text = choice.get("text") or ""
        reply = (PREFIX + text).split("<|", 1)[0].strip()
        tops = (choice.get("logprobs") or {}).get("top_logprobs") or []
        return {"reply": reply, "top": tops[0] if tops else {}, "latency_s": round(time.time() - t0, 3)}


# --------------------------------------------------------------------------- gateway


@app.function(image=gateway_image, secrets=[secret], cpu=0.25, memory=256, max_containers=2, scaledown_window=60)
@modal.concurrent(max_inputs=32)
@modal.asgi_app(label="halo-live")
def gateway():
    key = os.environ["LIVE_API_KEY"]
    api = FastAPI(title="halo live veto", docs_url=None, redoc_url=None, openapi_url=None)
    api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

    def auth(request: Request) -> None:
        got = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(got.encode(), key.encode()):
            raise HTTPException(401, "bad key")

    def state() -> str:
        s = budget.get("state", "cold")
        hb = float(budget.get("heartbeat", 0.0))
        return s if (s != "cold" and time.time() - hb < 3 * TICK_S) else "cold"

    def status_body() -> dict:
        used = spent()
        return {
            "state": state(),
            "spent_usd": round(used, 3),
            "cap_usd": CAP_USD,
            "budget_left": used < CAP_USD,
            "model": SERVED_NAME,
            "scaledown_s": SCALEDOWN_S,
        }

    @api.get("/v1/status")
    def status(request: Request):
        auth(request)
        return status_body()

    @api.post("/v1/wake")
    def wake(request: Request):
        auth(request)
        if spent() >= CAP_USD:
            raise HTTPException(402, "live-demo budget used up")
        if state() == "cold":
            budget["state"] = "warming"
            budget["heartbeat"] = time.time()
            Model().ping.spawn()
        return status_body()

    @api.post("/v1/veto")
    async def veto(request: Request):
        auth(request)
        if spent() >= CAP_USD:
            raise HTTPException(402, "live-demo budget used up")
        body = await request.json()
        if isinstance(body.get("messages"), list):
            msgs = body["messages"]
            if not all(isinstance(m, dict) and isinstance(m.get("content"), str) for m in msgs):
                raise HTTPException(400, "messages must be [{role, content}]")
            prompt = render_prompt_text(msgs) + PREFIX
        elif isinstance(body.get("prompt"), str):
            prompt = body["prompt"]
            if not prompt.endswith(PREFIX):
                prompt += PREFIX
        else:
            raise HTTPException(400, "send messages or prompt")
        if not prompt.startswith("<|start|>system<|message|>" + SYSTEM_START) or len(prompt) > MAX_PROMPT_CHARS:
            raise HTTPException(400, "prompt must be the sepsis-veto prompt (see golden-prompts.json)")
        seed = int(body.get("seed", 0)) % 3
        out = await Model().complete.remote.aio(prompt, seed)
        ok, decision, reason = parse_reply(out["reply"])
        pv = p_veto_from_top(out["top"])
        if pv is None:
            pv = 1.0 if (ok and decision == "hold") else 0.0
        return {
            "model": SERVED_NAME,
            "decision": decision,
            "reason": reason,
            "ok": ok,
            "p_veto": round(pv, 6),
            "keep_alarm": pv < TAU,
            "tau": TAU,
            "reply": out["reply"],
            "latency_s": out["latency_s"],
            "spent_usd": round(spent(), 3),
        }

    return api


# --------------------------------------------------------------------------- local helpers


@app.local_entrypoint()
def status():
    print(json.dumps({k: budget.get(k) for k in ("state", "spent_usd", "heartbeat", "warm_since")}, default=str))


@app.function(image=gateway_image)
def _reset(value: float) -> float:
    budget["spent_usd"] = value
    budget["state"] = "cold"
    return value


@app.local_entrypoint()
def reset_budget(value: float = 0.0):
    print("spent_usd ->", _reset.remote(value))
