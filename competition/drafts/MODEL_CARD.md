---
license: apache-2.0
base_model: unsloth/gpt-oss-20b-BF16
tags:
  - white-circle-halo-competition
  - halo
  - grpo
  - sft
  - clinical-ai
  - sepsis
  - gpt-oss
datasets:
  - lucy143/halo-sepsis-veto-data
---

# gpt-oss-20b Sepsis Alarm Veto (White Circle Halo Competition)

> **Submitted for the White Circle Halo Competition (`ft-gpt-oss` track).**
> Team lead: `@lucyellu` · Writeup: `[WRITEUP_URL]` · Code: `https://github.com/lucyellu/halo`

## What this model does

This checkpoint is a post-trained `unsloth/gpt-oss-20b-BF16` (LoRA r=32 on `q/k/v/o_proj`, streaming-merged to BF16) trained with **Halo 1.3.0** (SFT + offline GRPO with DAPO loss, KL regularization, and White Circle policy checks) to act as an hourly **clinical veto** behind a shortcut-free ICU sepsis screener (`models/signature-clean`, rebuilt from Morrill et al. 2019 without ICU stay time, measurement counts, or missingness splits).

Whenever the hourly screener raises an alarm, this model inspects the patient's 24-hour bedside vital-sign and lab chart plus the screener's calibrated risk score and decides whether to **keep** (`"alarm"`) or **veto** (`"hold"`) the alarm, accompanied by a 1–2 sentence reason citing chart values.

## Key results (held-out Hospital B, never seen in training)

Trained exclusively on PhysioNet/CinC 2019 **Hospital A** (80% split, 8,469 alarming patients), evaluated on **Hospital B** (natural 5.7% septic rate) using the official vendored PhysioNet 2019 utility scorer:

| System (veto behind LightGBM `signature-clean`) | Official Score (B mix) | Sepsis Cases Caught (On-Time 1st Alert) | False Alarms / Patient / Day | Alerts / Nurse / 12h Shift | SIRS False-Alarm Cut | General Skills |
|---|---:|---:|---:|---:|---:|---:|
| Screener alone (LightGBM `signature-clean`) | +0.1053 | 83.8% (31.5% on-time) | 4.84 | 5.43 | 0.0% | – |
| Base `gpt-oss-20b` veto (0.1% vetoes) | +0.1052 | 83.7% (31.4% on-time) | 4.83 | 5.42 | −0.1% | 89.5% |
| Reward-only GRPO (`grpo-live-v6-r1b`) | +0.1275 | 74.9% (27.5% on-time) | 1.92 (−60.3%) | 2.27 (−58.2%) | −57.5% | 83.0% |
| **White Circle GRPO (`grpo-wc-live-r1`)** | **+0.1348** | **75.6% (27.2% on-time)** | **2.27 (−53.1%)** | **2.66 (−51.0%)** | **−50.3%** | **82.5%** |

*Metrics: **Official Score** = PhysioNet 2019 normalized utility at Hospital B's real 5.7% sepsis rate (`0.0` = never alarm, `1.0` = perfect oracle). **Sepsis Cases Caught (On-Time 1st Alert)** = % of septic patients alerted by `onset + 3h` (parentheses = % whose very first alert lands inside `[onset − 12h, onset + 3h]`). **False Alarms / Patient / Day** = hourly false alarms per non-septic patient per 24h. **Alerts / Nurse / 12h Shift** = total alarms for one ICU nurse caring for 2 patients over a 12-hour shift. **General Skills** = 200-item math/IFEval/MMLU/tool-use sanity suite.*

*(Update table with `grpo-wc-live-r2` comparison and final 3-seed `judge_eval.py` numbers before publishing.)*

## Live attention sinks (`reset_sinks: false`)

Trained on Blackwell B200 (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) with `reset_sinks: false` and `attn_implementation: flash_attention_4` so all 24 layers retain their pretrained attention sinks intact. Preserving live sinks prevents the vLLM serving collapse observed under `reset_sinks: true` (0.065 → **0.825** on our 200-item general-skills regression suite: 100% tool use, 94% IFEval, 68% MMLU).

## Usage & Reproduction

```bash
python competition/sepsis/judge_eval.py \
  --model lucy143/gpt-oss-20b-sepsis-veto \
  --seed 0 \
  --out /tmp/sepsis-eval
```

## Intended use & limitations

- **Research demonstration only — not a medical device and not cleared for clinical care.**
- Trained on PhysioNet/CinC 2019 ICU stays (CC BY 4.0) from Hospital A; evaluated on Hospital B. No MIMIC data was used.
- In extreme prevalence surges (simulated flu season, 10.8% septic rate — double Hospital B's baseline), aggressive vetoing lowers utility relative to the unvetoed screener; a more conservative operating point (`grpo-live-v6-r1`) maintains positive paired wins even in flu season.
