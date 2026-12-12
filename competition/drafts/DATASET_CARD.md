---
pretty_name: "Qualm training data (sepsis alarm veto)"
license: cc-by-4.0
tags:
  - white-circle-halo-competition
  - halo
  - clinical-ai
  - sepsis
  - icu
  - grpo
  - sft
---

# Qualm training data

Qualm: a second reader for ICU sepsis alarms, built on gpt-oss-20b with Halo.

by Lucy Lu · GitHub [lucyellu](https://github.com/lucyellu) · Hugging Face [lucy143](https://huggingface.co/lucy143) · X [@laissez_fairie](https://x.com/laissez_fairie)

> **Dataset created for the White Circle Halo Competition (`ft-gpt-oss` track).**
> Team lead: `@lucyellu` · Code: `https://github.com/lucyellu/halo` · Model: `lucy143/gpt-oss-20b-sepsis-veto`

## Overview

Hourly ICU sepsis alarm veto examples derived strictly from **Hospital A (80% patient split)** of the public [PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) dataset (CC BY 4.0; Reyna et al., 2020). **Zero Hospital B patients appear anywhere in this dataset** (verified 0 overlap across 8,469 train / 941 validation patients vs 20,000 Hospital B patients). No MIMIC data is included.

## Construction

Generated reproducibly by `competition/sepsis/veto_port_data.py`:
1. Fit 5-fold GroupKFold (by patient ID) out-of-fold predictions of the shortcut-free 2019-winner LightGBM screener (`models/signature-clean`: no `ICULOS`, no `HospAdmTime`, no measurement counts, median-imputed `NaN`s) on all 16,269 Hospital A-train stays (630,917 hourly rows; 167,193 OOF alarm hours across 9,410 patients).
2. Sample every 3rd alarm hour per alarming patient to eliminate consecutive-hour near-duplicates while preserving the exact natural true/false alarm mix (~7.1% true alarms inside `[t_sepsis - 12h, t_sepsis + 3h]`, ~92.9% false alarms or premature >12h alarms).
3. Split strictly by patient ID (90% train / 10% validation):
   - `sft-train.jsonl`: **53,091** hourly alarm rows across 8,469 patients (3,735 true / 49,356 false, 7.04% true)
   - `sft-train-bal.jsonl`: **7,470** balanced warm-start subset (all 3,735 true + 3,735 random false train alarms)
   - `sft-val.jsonl`: **6,036** held-out Hospital A validation rows across 941 patients (475 true / 5,561 false)
   - `grpo-prompts.jsonl`: **53,091** prompts with ground-truth `(label, hbo, true_alarm, u_alarm, u_hold)` metadata for offline GRPO with reward v6 + White Circle policy scoring

The three-policy release also includes `wc3-scored-groups.jsonl`, the exact offline GRPO input with prompt, completions, and combined clinical and White Circle rewards. The `sft-adapter/` directory contains the original training adapter used as the GRPO starting point. The Halo reproduction command uses these artifacts.

## Row schema

- **SFT (`sft-train.jsonl`, `sft-train-bal.jsonl`, `sft-val.jsonl`):** `{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", "content": "{\"decision\": \"alarm\"|\"hold\", \"reason\": \"...\"}"}]}`
  - User prompt contains the 24-hour bedside chart window (vitals every 2 hours, all labs with abnormal flags) plus the screener's calibrated risk score and alarm threshold (`0.50`).
  - Assistant target contains the keep/veto decision and a 1–2 sentence reason citing concrete numeric values from the chart.
- **GRPO (`grpo-prompts.jsonl`):** `{"case_id", "label", "hbo", "true_alarm", "score", "u_alarm", "u_hold", "prompt"}`

## Attribution & License

Derived from the PhysioNet/CinC Challenge 2019 database (Reyna et al., *Early Prediction of Sepsis from Clinical Data*, Critical Care Medicine 2020), distributed under **CC BY 4.0**. Feature design adapts Morrill et al. (2019), *"The Signature-Based Model for Early Detection of Sepsis from Electronic Health Records in the Intensive Care Unit"*.
