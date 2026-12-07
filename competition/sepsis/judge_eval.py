"""Task 5: Judges' single-command evaluation pipeline for the clean signature screener + gpt-oss-20b veto.

Draws fresh distinct hospital B patients via `sample_unit` (from all 20,000 B patients at B's real 5.7% septic mix),
runs the pinned clean 2019-winner port (`competition/sepsis/models/signature-clean`, pure-NumPy LightGBM, zero
extra installs), consults `--model` via vLLM on every screener alarm hour to keep or veto with a chart-cited reason,
and scores both screener-alone and screener+veto with the vendored official 2019 Challenge utility scorer.

  python competition/sepsis/judge_eval.py --model unsloth/gpt-oss-20b-BF16 --seed 0 --out /tmp/sepsis-eval-base
  python competition/sepsis/judge_eval.py --model <HF_MODEL_OR_PATH> --seed 0 --out /tmp/sepsis-eval-trained
"""

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from evaluate_sepsis_score import evaluate_sepsis_score  # noqa: E402
from lgbm_numpy import predict as lgbm_predict  # noqa: E402
from reward import parse  # noqa: E402

VITALS_SIG = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LABS_SIG = [
    "EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium",
    "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets",
]  # fmt: skip
STATIC_SIG = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
SIGNATURE_VARS = ["BUN/CR", "PartialSOFA", "MAP", "HR", "SBP"]
LYNDON = ["1", "2", "12", "112", "122"]

VITALS_CHART = [
    ("HR", "HR"), ("O2Sat", "SpO2"), ("Temp", "Temp C"), ("SBP", "SBP"),
    ("MAP", "MAP"), ("DBP", "DBP"), ("Resp", "RR"), ("FiO2", "FiO2"),
]  # fmt: skip
LABS_CHART = [
    ("BaseExcess", "Base excess", "mmol/L", -3, 3),
    ("HCO3", "Bicarbonate", "mmol/L", 22, 29),
    ("pH", "pH", "", 7.35, 7.45),
    ("PaCO2", "pCO2", "mmHg", 35, 45),
    ("SaO2", "SaO2", "%", 94, 100),
    ("AST", "AST", "U/L", 0, 40),
    ("BUN", "Urea nitrogen", "mg/dL", 7, 20),
    ("Alkalinephos", "Alkaline phosphatase", "U/L", 40, 130),
    ("Calcium", "Calcium", "mg/dL", 8.5, 10.5),
    ("Chloride", "Chloride", "mmol/L", 96, 108),
    ("Creatinine", "Creatinine", "mg/dL", 0.5, 1.2),
    ("Bilirubin_direct", "Bilirubin, direct", "mg/dL", 0, 0.3),
    ("Glucose", "Glucose", "mg/dL", 70, 140),
    ("Lactate", "Lactate", "mmol/L", 0.5, 2.0),
    ("Magnesium", "Magnesium", "mg/dL", 1.6, 2.6),
    ("Phosphate", "Phosphate", "mg/dL", 2.5, 4.5),
    ("Potassium", "Potassium", "mmol/L", 3.5, 5.1),
    ("Bilirubin_total", "Bilirubin, total", "mg/dL", 0.1, 1.2),
    ("TroponinI", "Troponin I", "ng/mL", 0, 0.04),
    ("Hct", "Hematocrit", "%", 36, 50),
    ("Hgb", "Hemoglobin", "g/dL", 12, 17),
    ("PTT", "PTT", "s", 25, 36),
    ("WBC", "White blood cells", "K/uL", 4, 12),
    ("Fibrinogen", "Fibrinogen", "mg/dL", 200, 400),
    ("Platelets", "Platelet count", "K/uL", 150, 400),
]
SYSTEM = """You are the ICU physician covering this patient right now, at the last hour shown. You see only the
chart below: bedside vital signs and lab results, timed in hours since ICU admission. There are no notes, medication
lists or culture results."""
TASK = """An hourly sepsis screener (LightGBM on chart values, rolling stats and path signatures) has raised a sepsis
alarm for this patient: risk score {score:.2f}, alarm threshold {threshold:.2f}. Keep the alarm, or veto it. Veto only
when the chart shows that sepsis has not started in the last few hours and is unlikely to start within the next 12
hours: a missed sepsis costs far more than a false alarm.

Answer with one JSON object only, no other text: {{"decision": "alarm" to keep it or "hold" to veto it, "reason": one or
two sentences citing the chart values behind the decision}}."""

DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3
WINDOW_H = 24
NURSE_PATIENTS = 2
SHIFT_H = 12
UNIT_WEIGHT = 4.0
PREFIX = '{"decision": "'
NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

UNITS = {
    "typical_B": lambda p: np.zeros(len(p), bool),
    "older": lambda p: (p.Age > 75).to_numpy(),
    "younger": lambda p: (p.Age < 50).to_numpy(),
    "surgical_heavy": lambda p: (p.Unit2 == 1).to_numpy(),
    "medical_heavy": lambda p: (p.Unit1 == 1).to_numpy(),
    "flu_season": lambda p: (p.septic == 1).to_numpy(),
}


def fmt(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


def windows(values, row, w):
    n = len(values)
    out = np.full((n, w, values.shape[1]), np.nan)
    for k in range(w):
        idx = np.flatnonzero(row >= k)
        out[idx, w - 1 - k] = values[idx - k]
    return out


def partial_sofa(f):
    plt, bil, cre = (f[c].to_numpy() for c in ("Platelets", "Bilirubin_total", "Creatinine"))
    platelets = np.where(np.isnan(plt), 0, 4 - np.digitize(plt, [20, 50, 100, 150]))
    bili = np.where(np.isnan(bil), 0, np.digitize(bil, [1.2 - 1e-12, 1.9, 5.9, 11.9], right=True))
    creat = np.where(np.isnan(cre), 0, np.digitize(cre, [1.2 - 1e-12, 1.9, 3.4, 4.9], right=True))
    return platelets + bili + creat + (f.MAP.to_numpy() < 70)


def logsig3(path):
    s1, s2, s3 = np.zeros((len(path), 2)), np.zeros((len(path), 2, 2)), np.zeros((len(path), 2, 2, 2))
    for e in np.diff(path, axis=1).transpose(1, 0, 2):
        e2 = np.einsum("ni,nj->nij", e, e) / 2
        s3 = (
            s3
            + np.einsum("nij,nk->nijk", s2, e)
            + np.einsum("ni,njk->nijk", s1, e2)
            + np.einsum("nij,nk->nijk", e2, e) / 3
        )
        s2 = s2 + np.einsum("ni,nj->nij", s1, e) + e2
        s1 = s1 + e
    l2 = s2 - np.einsum("ni,nj->nij", s1, s1) / 2
    l3 = (
        s3
        - (np.einsum("ni,njk->nijk", s1, s2) + np.einsum("nij,nk->nijk", s2, s1)) / 2
        + np.einsum("ni,nj,nk->nijk", s1, s1, s1) / 3
    )
    return np.stack([s1[:, 0], s1[:, 1], l2[:, 0, 1], l3[:, 0, 0, 1], l3[:, 0, 1, 1]], axis=1)


def sig_features(frame):
    row = frame.groupby("pid").cumcount().to_numpy()
    f = frame[VITALS_SIG + LABS_SIG].groupby(frame.pid).ffill()
    f[STATIC_SIG] = frame[STATIC_SIG].to_numpy()
    f["ShockIndex"] = f.HR / f.SBP
    f["PartialSOFA"] = partial_sofa(f)
    f["BUN/CR"] = f.BUN / f.Creatinine
    feats = {}
    w7 = windows(f[VITALS_SIG].to_numpy(float), row, 7)
    centered = w7 - w7.mean(axis=1, keepdims=True)
    for i in (2, 3):
        feats |= {f"moment{i}_{c}": v for c, v in zip(VITALS_SIG, ((centered**i).sum(1) / 6).T, strict=True)}
    w6 = windows(f[VITALS_SIG].to_numpy(float), row, 6)
    feats |= {f"max6_{c}": v for c, v in zip(VITALS_SIG, w6.max(1).T, strict=True)}
    feats |= {f"min6_{c}": v for c, v in zip(VITALS_SIG, w6.min(1).T, strict=True)}
    for c in SIGNATURE_VARS:
        w = windows(np.nan_to_num(f[[c]].to_numpy(float), nan=0.0), row, 7)[:, :, 0]
        rep = np.repeat(w, 2, axis=1)
        sig = np.full((len(w), len(LYNDON)), np.nan)
        full = row >= 6
        sig[full] = logsig3(np.stack([rep[full, 1:], rep[full, :-1]], axis=2))
        feats |= {f"logsig_{c}_{word}": sig[:, j] for j, word in enumerate(LYNDON)}
    return pd.concat([f.reset_index(drop=True), pd.DataFrame(feats)], axis=1)


def sample_unit_B(unit: str, n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw n distinct hospital B patients via units.sample_unit logic from all 20,000 B patients."""
    meta = pd.read_csv(HERE / "data" / "ch2019-patients.csv")
    b = meta[meta.set == "B"].sort_values("pid").reset_index(drop=True)
    frame_all = pd.read_parquet(HERE / "data" / "ch2019-setB.parquet")
    first = frame_all.groupby("pid")[["Age", "Unit1", "Unit2"]].first()
    pool = b.set_index("pid")[["septic", "first_label_hour"]].join(first).reset_index()
    favored = UNITS[unit](pool)
    w = np.where(favored, 2.0 if unit == "flu_season" else UNIT_WEIGHT, 1.0)
    idx = np.random.default_rng(seed).choice(len(pool), size=n, replace=False, p=w / w.sum())
    picked = pool.iloc[idx].reset_index(drop=True)
    sub = frame_all[frame_all.pid.isin(set(picked.pid))].sort_values(["pid", "ICULOS"]).reset_index(drop=True)
    return picked, sub


def render_stay_prompts(frame: pd.DataFrame, alarm_mask: np.ndarray, probs: np.ndarray) -> list[dict]:
    """Render veto chat prompts for every hour where alarm_mask is True."""
    frame = frame.assign(_alarm=alarm_mask, _prob=probs)
    alarm_pids = set(frame.loc[frame._alarm, "pid"].unique())
    prompts = []
    for pid, stay in frame[frame.pid.isin(alarm_pids)].groupby("pid", sort=False):
        age, sex = float(stay.Age.iloc[0]), int(stay.Gender.iloc[0])
        band = f"{int(age // 10) * 10}s" if age < 90 else "90+"
        hours_arr = stay.ICULOS.to_numpy(int)
        v_cols = [(name, stay[col].to_numpy(float)) for col, name in VITALS_CHART]
        l_cols = [(name, unit, lo, hi, stay[col].to_numpy(float)) for col, name, unit, lo, hi in LABS_CHART]
        v_lines, l_lines = [], []
        for i in range(len(stay)):
            h = int(hours_arr[i])
            v_lines.append([f"+{h:03d}:00  VITAL {nm} {fmt(float(a[i]))}" for nm, a in v_cols if not np.isnan(a[i])])
            ll = []
            for nm, u, lo, hi, a in l_cols:
                val = a[i]
                if not np.isnan(val):
                    fl = " (abnormal)" if not lo <= val <= hi else ""
                    ll.append(f"+{h:03d}:00  LAB   {nm} {fmt(float(val))}{' ' + u if u else ''}{fl}")
            l_lines.append(ll)
        al_idx = np.flatnonzero(stay._alarm.to_numpy(bool))
        prob_arr = stay._prob.to_numpy(float)
        for j in al_idx:
            cut = int(hours_arr[j])
            lo = int(np.searchsorted(hours_arr, cut - WINDOW_H, side="right"))
            lines = []
            for i in range(lo, j + 1):
                if (cut - int(hours_arr[i])) % 2 == 0:
                    lines.extend(v_lines[i])
                lines.extend(l_lines[i])
            head = (
                f"Patient: {'M' if sex else 'F'}, age band {band}\nAdmission: ICU\nChart shown: the "
                f"{min(cut, WINDOW_H)} hours up to hour {cut} of the ICU stay (times are hours since ICU admission)"
            )
            chart = head + "\n\n" + "\n".join(lines)
            score = float(prob_arr[j])
            prompts.append(
                {
                    "case_id": f"{pid}@h{cut}",
                    "prompt": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"{TASK.format(score=score, threshold=0.50)}\n\n<chart>\n{chart}\n</chart>"},
                    ],
                }
            )
    return prompts


def p_veto_from_logprobs(top) -> float | None:
    hold = alarm = 0.0
    if isinstance(top, dict):
        items = []
        for k, v in top.items():
            if hasattr(v, "decoded_token") and hasattr(v, "logprob"):
                items.append((v.decoded_token or "", float(v.logprob)))
            else:
                items.append((str(k), float(v)))
    elif isinstance(top, list):
        items = [(str(d.get("token", "")), float(d.get("logprob", -1e9))) for d in top if isinstance(d, dict)]
    else:
        return None
    for tok_str, lp in items:
        word = tok_str.strip()
        if word and "hold".startswith(word):
            hold += math.exp(lp)
        elif word and "alarm".startswith(word):
            alarm += math.exp(lp)
    return hold / (hold + alarm) if hold + alarm else None


def detect_is_nemotron(model_path: str, mamba_fp32: bool = False) -> bool:
    if mamba_fp32 or "nemotron" in model_path.lower():
        return True
    cfg_p = Path(model_path) / "config.json"
    if cfg_p.exists():
        try:
            mt = str(json.loads(cfg_p.read_text(encoding="utf-8")).get("model_type", ""))
            return mt.startswith("nemotron")
        except Exception:  # noqa: BLE001
            return False
    return False


def render_prompt_text(messages: list[dict], chat_template_path: Path | None, tok=None, is_nemotron: bool = False) -> str:
    """Render chat messages deterministically so /v1/completions, vllm.LLM, and transformers share identical prompts."""
    if chat_template_path and chat_template_path.exists() and not is_nemotron:
        name = chat_template_path.name.lower()
        if "gpt-oss-multiturn" in name:
            parts = []
            for m in messages:
                role, content = m["role"], m["content"]
                if role in ("system", "user"):
                    parts.append(f"<|start|>{role}<|message|>{content}<|end|>")
                elif role == "assistant":
                    parts.append(
                        f"<|start|>assistant<|channel|>analysis<|message|><|end|>"
                        f"<|start|>assistant<|channel|>final<|message|>{content}<|return|>"
                    )
            parts.append("<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>")
            return "".join(parts)
        if tok is not None:
            tmpl = chat_template_path.read_text(encoding="utf-8")
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, chat_template=tmpl)

    if tok is not None:
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Pure-Python ChatML no-thinking fallback (used if --base-url serves a ChatML/Nemotron alias without local weights)
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n" if is_nemotron else "<|im_start|>assistant\n")
    return "".join(parts)


FINAL_MARKER_RE = re.compile(r".*(?:<\|channel\|>final<\|message\|>|</think>)", re.S)
SPECIAL_TOK_RE = re.compile(r"<\|[a-z_]+\|>")


def strip_thinking(text: str) -> str:
    return SPECIAL_TOK_RE.sub("", FINAL_MARKER_RE.sub("", text, count=1)).strip()


def run_openai_veto(
    base_url: str,
    model: str,
    prompts: list[dict],
    chat_template_path: Path | None,
    max_tokens: int,
    seed: int,
    workers: int = 64,
) -> dict[str, dict]:
    """Evaluate against an OpenAI-compatible vLLM endpoint (--base-url or VLLM_SERVER_URL).

    Uses /v1/completions with explicit rendered no-thinking template + PREFIX so a default `vllm serve`
    (started without --chat-template) never wastes max_tokens inside Harmony `<|channel|>analysis` chain-of-thought.
    Falls back to /v1/chat/completions with extended token budget if /v1/completions is unavailable.
    """
    import urllib.error  # noqa: PLC0415

    comp_url = f"{base_url.rstrip('/')}/completions"
    chat_url = f"{base_url.rstrip('/')}/chat/completions"
    is_nemotron = detect_is_nemotron(model) or not (chat_template_path and chat_template_path.exists())
    use_harmony = bool(chat_template_path and "harmony" in chat_template_path.name.lower())

    def call_completions(r: dict) -> tuple[str, dict]:
        rendered = render_prompt_text(r["prompt"], chat_template_path, tok=None, is_nemotron=is_nemotron)
        prompt_str = rendered if use_harmony else (rendered + PREFIX)
        body = {
            "model": model,
            "prompt": prompt_str,
            "temperature": 0.0,
            "seed": seed,
            "max_tokens": max_tokens,
            "logprobs": 20,
        }
        req = urllib.request.Request(comp_url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.load(resp)
        choice = data["choices"][0]
        raw_text = choice.get("text") or ""
        reply = strip_thinking(raw_text) if use_harmony else (PREFIX + raw_text).split("<|", 1)[0].strip()
        ok, alarm, _, _ = parse(reply)
        lp_obj = (choice.get("logprobs") or {}).get("top_logprobs") or []
        pv = p_veto_from_logprobs(lp_obj[0]) if (lp_obj and not use_harmony) else None
        if pv is None:
            pv = 0.0 if (ok and alarm) else (1.0 if ok else 0.0)
        return r["case_id"], {"case_id": r["case_id"], "ok": ok, "alarm": alarm, "p_veto": pv, "reply": reply}

    def call_chat_fallback(r: dict) -> tuple[str, dict]:
        body = {
            "model": model,
            "messages": r["prompt"],
            "temperature": 0.0,
            "seed": seed,
            "max_tokens": max(max_tokens, 512),
        }
        req = urllib.request.Request(chat_url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.load(resp)
        msg = data["choices"][0]["message"]
        raw = msg.get("content") or ""
        reply = strip_thinking(raw)
        ok, alarm, _, _ = parse(reply)
        pv = 0.0 if (ok and alarm) else (1.0 if ok else 0.0)
        return r["case_id"], {"case_id": r["case_id"], "ok": ok, "alarm": alarm, "p_veto": pv, "reply": reply}

    # Probe first prompt on /completions; fall back to /chat/completions only on HTTP 400/404/405
    runner = call_completions
    if prompts:
        try:
            first_k, first_v = call_completions(prompts[0])
            out = {first_k: first_v}
            rest = prompts[1:]
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404, 405, 501):
                runner = call_chat_fallback
                out = {}
                rest = prompts
            else:
                raise
    else:
        return {}

    with cf.ThreadPoolExecutor(workers) as pool:
        for k, v in pool.map(runner, rest):
            out[k] = v
    return out


def run_vllm_veto(
    model_path: str,
    prompts: list[dict],
    chat_template_path: Path | None,
    max_tokens: int,
    seed: int,
    trust_remote_code: bool = False,
    mamba_fp32: bool = False,
) -> dict[str, dict]:
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    is_nemotron = detect_is_nemotron(model_path, mamba_fp32=mamba_fp32)
    use_harmony = bool(chat_template_path and "harmony" in chat_template_path.name.lower())
    extra = {}
    if is_nemotron:
        trust_remote_code = True
        extra["mamba_ssm_cache_dtype"] = "float32"
    else:
        extra["enable_prefix_caching"] = True

    llm = LLM(
        model_path,
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        seed=seed,
        max_num_seqs=256,
        trust_remote_code=trust_remote_code,
        **extra,
    )
    tok = llm.get_tokenizer()
    params = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        logprobs=None if use_harmony else 20,
        skip_special_tokens=False,
    )
    out = {}
    for start in range(0, len(prompts), 4000):
        chunk = prompts[start : start + 4000]
        texts = [
            render_prompt_text(r["prompt"], chat_template_path, tok=tok, is_nemotron=is_nemotron)
            + ("" if use_harmony else PREFIX)
            for r in chunk
        ]
        for r, o in zip(chunk, llm.generate(texts, params, use_tqdm=False), strict=True):
            gen = o.outputs[0]
            if use_harmony:
                raw = gen.text
                if "<|channel|>final<|message|>" in raw:
                    think_part, final_part = raw.split("<|channel|>final<|message|>", 1)
                    thinking = think_part.split("<|channel|>analysis<|message|>", 1)[-1].split("<|end|>", 1)[0].strip()
                    reply = final_part.split("<|", 1)[0].strip()
                else:
                    thinking = ""
                    reply = raw.split("<|", 1)[0].strip()
                ok, alarm, _, _ = parse(reply)
                pv = 0.0 if (ok and alarm) else (1.0 if ok else 0.0)
                out[r["case_id"]] = {"case_id": r["case_id"], "ok": ok, "alarm": alarm, "p_veto": pv, "reply": reply, "thinking": thinking}
            else:
                reply = PREFIX + gen.text
                ok, alarm, _, _ = parse(reply.split("<|", 1)[0].strip())
                pv = p_veto_from_logprobs(gen.logprobs[0]) if gen.logprobs else None
                if pv is None:
                    pv = 0.0 if (ok and alarm) else (1.0 if ok else 0.0)
                out[r["case_id"]] = {"case_id": r["case_id"], "ok": ok, "alarm": alarm, "p_veto": pv, "reply": reply}
    return out


def run_transformers_veto(
    model_path: str,
    prompts: list[dict],
    chat_template_path: Path | None,
    max_tokens: int,
    seed: int,
    batch_size: int = 24,
    trust_remote_code: bool = False,
) -> dict[str, dict]:
    """Fallback inside Halo trainer containers (halo:hopper / halo:blackwell) where vLLM is not installed."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    torch.manual_seed(seed)
    is_nemotron = detect_is_nemotron(model_path)
    if is_nemotron:
        trust_remote_code = True

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    model.eval()

    texts = [
        render_prompt_text(r["prompt"], chat_template_path, tok=tok, is_nemotron=is_nemotron) + PREFIX
        for r in prompts
    ]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))

    # Identify candidate token IDs starting with "hold" or "alarm" for exact first-token p_veto
    hold_ids, alarm_ids = [], []
    for tid in range(min(tok.vocab_size, 256000)):
        piece = (tok.decode([tid]) or "").strip()
        if piece and "hold".startswith(piece):
            hold_ids.append(tid)
        elif piece and "alarm".startswith(piece):
            alarm_ids.append(tid)

    out = {}
    gen_tokens = min(max_tokens, 64)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            gen = model.generate(
                **batch,
                max_new_tokens=gen_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=tok.pad_token_id,
            )
        probs0 = torch.softmax(gen.scores[0].float(), dim=-1)
        in_len = batch["input_ids"].shape[1]
        for b_pos, i in enumerate(idx):
            r = prompts[i]
            seq = gen.sequences[b_pos, in_len:]
            decoded = tok.decode(seq, skip_special_tokens=False)
            reply = (PREFIX + decoded).split("<|", 1)[0].strip()
            ok, alarm, _, _ = parse(reply)
            p_h = float(probs0[b_pos, hold_ids].sum().item()) if hold_ids else 0.0
            p_a = float(probs0[b_pos, alarm_ids].sum().item()) if alarm_ids else 0.0
            pv = (p_h / (p_h + p_a)) if (p_h + p_a) > 0 else (0.0 if (ok and alarm) else (1.0 if ok else 0.0))
            out[r["case_id"]] = {"case_id": r["case_id"], "ok": ok, "alarm": alarm, "p_veto": pv, "reply": reply}
    return out


def official_score(hours: pd.DataFrame, prob: np.ndarray, pred: np.ndarray) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        ld, pd_dir = Path(tmp) / "labels", Path(tmp) / "preds"
        ld.mkdir()
        pd_dir.mkdir()
        h = hours.assign(p=prob, b=pred.astype(int))
        for pid, g in h.groupby("pid", sort=False):
            (ld / f"{pid}.psv").write_text("SepsisLabel\n" + "\n".join(str(int(v)) for v in g.SepsisLabel) + "\n", encoding="utf-8")
            (pd_dir / f"{pid}.psv").write_text(
                "PredictedProbability|PredictedLabel\n" + "\n".join(f"{p:.6f}|{b}" for p, b in zip(g.p, g.b, strict=True)) + "\n",
                encoding="utf-8",
            )
        auroc, auprc, acc, f1, util = evaluate_sepsis_score(str(ld), str(pd_dir))
    return {
        "official_utility": round(float(util), 4),
        "auroc": round(float(auroc), 4),
        "auprc": round(float(auprc), 4),
        "accuracy": round(float(acc), 4),
        "f_measure": round(float(f1), 4),
    }


def clinical_metrics(hours: pd.DataFrame, pred: np.ndarray, sirs_row: np.ndarray) -> dict:
    h = hours.assign(kept=pred)
    first = h[h.kept].groupby("pid").cut.min()
    pts = h.groupby("pid").agg(septic=("septic", "first"), onset=("onset", "first"), hours=("cut", "size"))
    pts["first"] = first.reindex(pts.index)
    sep, non = pts[pts.septic == 1], pts[pts.septic == 0]
    lead = sep.onset - sep["first"]
    detected = lead.between(-DT_LATE, -DT_EARLY)
    early = lead > -DT_EARLY
    non_hours = int(h[h.septic == 0].kept.sum())
    non_days = max(non.hours.sum() / 24.0, 1e-9)
    alerts_nurse = float(pred.mean() * SHIFT_H * NURSE_PATIENTS)
    # SIRS look-alike non-septic slice
    non_mask = (hours.septic == 0).to_numpy()
    sirs_pids = set(hours.loc[non_mask & sirs_row, "pid"].unique())
    s_mask = hours.pid.isin(sirs_pids).to_numpy()
    s_non_h = int(pred[s_mask].sum())
    s_days = max(int(s_mask.sum()) / 24.0, 1e-9)
    return {
        "patients": len(pts),
        "septic_patients": len(sep),
        "septic_rate": round(float(len(sep) / max(1, len(pts))), 4),
        "sensitivity": round(float(detected.mean()), 4),
        "early_alarm_share": round(float(early.mean()), 4),
        "any_alarm_by_onset+3": round(float(sep["first"].notna().mean()), 4),
        "median_lead_h": float(lead[detected].median()) if detected.any() else None,
        "false_alarms_per_patient_day": round(non_hours / non_days, 3),
        "alerts_per_nurse_per_shift": round(alerts_nurse, 3),
        "non_septic_ever_alarmed": round(float(non["first"].notna().mean()), 4),
        "kept_alarm_hours": int(pred.sum()),
        "sirs_lookalike_patients": len(sirs_pids),
        "sirs_lookalike_fa_per_patient_day": round(s_non_h / s_days, 3),
        "sirs_lookalike_alarm_hours": s_non_h,
    }


def sirs_flags_hourly(frame: pd.DataFrame) -> np.ndarray:
    ff = frame.groupby("pid", sort=False)[["Temp", "HR", "Resp", "PaCO2", "WBC"]].ffill(limit=23)
    temp = (ff["Temp"] > 38) | (ff["Temp"] < 36)
    hr = ff["HR"] > 90
    resp = (ff["Resp"] > 20) | (ff["PaCO2"] < 32)
    wbc = (ff["WBC"] > 12) | (ff["WBC"] < 4)
    return (temp.fillna(False).astype(int) + hr.fillna(False).astype(int) + resp.fillna(False).astype(int) + wbc.fillna(False).astype(int)).to_numpy() >= 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF Hub ID or local directory of gpt-oss-20b (base or fine-tuned)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unit", default="typical_B", choices=tuple(UNITS))
    ap.add_argument("--n-patients", type=int, default=3000, help="distinct hospital B patients drawn via sample_unit")
    ap.add_argument("--screener", default=str(HERE / "models" / "signature-clean"))
    ap.add_argument("--chat-template", default="")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--tau", type=float, default=0.5, help="P(veto) threshold (default 0.5 = greedy decision)")
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL"), help="optional OpenAI-compatible vLLM URL")
    ap.add_argument("--backend", choices=("auto", "vllm", "transformers", "openai"), default="auto")
    ap.add_argument("--batch-size", type=int, default=24, help="batch size for transformers fallback")
    ap.add_argument("--trust-remote-code", action="store_true", default=True)
    ap.add_argument("--mamba-fp32", action="store_true", default=True)
    ap.add_argument("--out", default="/tmp/sepsis-eval")
    ap.add_argument("--dry-run-screener", action="store_true", help="skip vLLM and evaluate screener alone (CPU check)")
    args = ap.parse_args()

    t0 = time.time()
    picked, frame = sample_unit_B(args.unit, args.n_patients, args.seed)
    meta = json.loads((Path(args.screener) / "meta.json").read_text(encoding="utf-8"))
    x = sig_features(frame)[meta["features"]]
    if meta.get("medians"):
        x = x.fillna(pd.Series(meta["medians"]))
    gain = lgbm_predict(Path(args.screener) / "model.txt", x.to_numpy())
    prob_scr = 1.0 / (1.0 + np.exp(-(gain - meta["threshold"]) / meta["scale"]))
    alarm_scr = gain >= meta["threshold"]

    frame["row"] = frame.groupby("pid").cumcount()
    first = frame[frame.SepsisLabel == 1].groupby("pid").row.min()
    t_sepsis = (first - DT_OPTIMAL).reindex(frame.pid).to_numpy()
    keep = np.isnan(t_sepsis) | (frame.row.to_numpy() <= t_sepsis + DT_LATE)

    sirs_all = sirs_flags_hourly(frame)
    hours = pd.DataFrame(
        {
            "pid": frame.pid.to_numpy()[keep],
            "row": frame.row.to_numpy()[keep],
            "cut": frame.ICULOS.to_numpy(int)[keep],
            "SepsisLabel": frame.SepsisLabel.to_numpy(int)[keep],
            "septic": frame.groupby("pid").SepsisLabel.transform("max").to_numpy(int)[keep],
            "onset": frame.pid.map(picked.set_index("pid").first_label_hour + 6).to_numpy()[keep],
        }
    )
    prob_scr = prob_scr[keep]
    alarm_scr = alarm_scr[keep]
    sirs_row = sirs_all[keep]
    t_scr = time.time() - t0
    print(f"[RUNTIME] setup+screener: {t_scr:.1f}s ({t_scr / 60:.2f} min) [budget: <=30 min -> {'OK' if t_scr <= 1800 else 'OVER'}]", flush=True)

    scr_res = official_score(hours, prob_scr, alarm_scr) | clinical_metrics(hours, alarm_scr, sirs_row)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run_screener:
        summary = {"model": args.model, "seed": args.seed, "unit": args.unit, "n_patients": args.n_patients,
                   "screener_seconds": round(t_scr, 1), "alarm_hours": int(alarm_scr.sum()), "screener_alone": scr_res}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=1))
        return

    prompts = render_stay_prompts(frame[keep].reset_index(drop=True), alarm_scr, prob_scr)
    chat_tmpl = Path(args.chat_template) if args.chat_template else None
    backend = args.backend
    if backend == "auto":
        if args.base_url:
            backend = "openai"
        else:
            try:
                import vllm  # noqa: F401, PLC0415

                backend = "vllm"
            except ImportError:
                backend = "transformers"

    t1 = time.time()
    if backend == "openai":
        if not args.base_url:
            raise SystemExit("--backend openai requires --base-url or VLLM_SERVER_URL")
        replies = run_openai_veto(args.base_url, args.model, prompts, chat_tmpl, args.max_tokens, args.seed)
    elif backend == "vllm":
        replies = run_vllm_veto(
            args.model,
            prompts,
            chat_tmpl,
            args.max_tokens,
            args.seed,
            trust_remote_code=args.trust_remote_code,
            mamba_fp32=args.mamba_fp32,
        )
    else:
        replies = run_transformers_veto(
            args.model,
            prompts,
            chat_tmpl,
            args.max_tokens,
            args.seed,
            batch_size=args.batch_size,
            trust_remote_code=args.trust_remote_code,
        )
    t_llm = time.time() - t1
    print(f"[RUNTIME] {backend}_eval ({len(prompts)} alarms): {t_llm:.1f}s ({t_llm / 60:.2f} min) [budget: <=120 min -> {'OK' if t_llm <= 7200 else 'OVER'}]", flush=True)

    keys = (hours.pid + "@h" + hours.cut.astype(str)).to_numpy()
    veto = np.array([a and ((replies[k]["p_veto"] or 0.0) >= args.tau) for k, a in zip(keys, alarm_scr, strict=True)])
    kept = alarm_scr & ~veto
    prob_veto = np.where(kept, 0.5 + prob_scr / 2.0, prob_scr / 2.0)

    in_window = ((hours.septic == 1) & (hours.onset - hours.cut <= -DT_EARLY) & (hours.onset - hours.cut >= -DT_LATE)).to_numpy()
    v_tot = int(veto.sum())
    v_wrong = int((veto & in_window).sum())
    ok_n = sum(1 for r in replies.values() if r["ok"])
    has_num = sum(1 for r in replies.values() if NUM_RE.search(r["reply"]))

    veto_res = official_score(hours, prob_veto, kept) | clinical_metrics(hours, kept, sirs_row) | {
        "vetoes": v_tot,
        "vetoes_right": v_tot - v_wrong,
        "vetoes_wrong": v_wrong,
        "veto_precision": round((v_tot - v_wrong) / max(1, v_tot), 4) if v_tot else None,
        "parse_rate": round(ok_n / max(1, len(replies)), 4),
        "reason_has_number_rate": round(has_num / max(1, len(replies)), 4),
        "utility_minus_screener": round(official_score(hours, prob_veto, kept)["official_utility"] - scr_res["official_utility"], 4),
        "false_alarm_reduction_pct": round(
            100.0 * (scr_res["false_alarms_per_patient_day"] - clinical_metrics(hours, kept, sirs_row)["false_alarms_per_patient_day"])
            / max(scr_res["false_alarms_per_patient_day"], 1e-9),
            2,
        ),
        "alerts_nurse_shift_reduction_pct": round(
            100.0 * (scr_res["alerts_per_nurse_per_shift"] - clinical_metrics(hours, kept, sirs_row)["alerts_per_nurse_per_shift"])
            / max(scr_res["alerts_per_nurse_per_shift"], 1e-9),
            2,
        ),
    }

    with open(out_dir / "replies.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in replies.values():
            f.write(json.dumps(r) + "\n")

    t_tot = time.time() - t0
    t_non_vllm = t_tot - t_llm
    print(
        f"[RUNTIME] total={t_tot:.1f}s ({t_tot / 60:.2f} min) | "
        f"non_vllm_setup_and_scoring={t_non_vllm:.1f}s ({t_non_vllm / 60:.2f} min, <=30 min {'OK' if t_non_vllm <= 1800 else 'OVER'}) | "
        f"vllm_eval={t_llm:.1f}s ({t_llm / 60:.2f} min, <=120 min {'OK' if t_llm <= 7200 else 'OVER'})",
        flush=True,
    )
    summary = {
        "model": args.model,
        "seed": args.seed,
        "unit": args.unit,
        "n_patients": args.n_patients,
        "tau": args.tau,
        "alarm_hours": int(alarm_scr.sum()),
        "screener_seconds": round(t_scr, 1),
        "vllm_seconds": round(t_llm, 1),
        "non_vllm_seconds": round(t_non_vllm, 1),
        "total_seconds": round(t_tot, 1),
        "screener_alone": scr_res,
        "veto_pipeline": veto_res,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
