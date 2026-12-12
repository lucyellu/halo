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
  - lucy143/halo-sepsis-veto-training
---

# Qualm: gpt-oss-20b sepsis alarm veto

Qualm: a second reader for ICU sepsis alarms, built on gpt-oss-20b with Halo.

by Lucy Lu · GitHub [lucyellu](https://github.com/lucyellu) · Hugging Face [lucy143](https://huggingface.co/lucy143) · X [@laissez_fairie](https://x.com/laissez_fairie)

> **Submitted for the White Circle Halo Competition (`ft-gpt-oss` track).**
> Team lead: `@lucyellu` · Writeup: `https://huggingface.co/spaces/lucy143/halo-sepsis-veto` · Code: `https://github.com/lucyellu/halo/tree/work` · Live Demo: `https://catching-sepsis-sooner.lovable.app`

## What this model does

This checkpoint is a post-trained `unsloth/gpt-oss-20b-BF16` (LoRA r=32 on `q/k/v/o_proj`, streaming-merged to BF16) trained with **Halo 1.3.0** (SFT + offline GRPO with DAPO loss, KL regularization, and White Circle policy checks) to act as an hourly **clinical veto** behind a shortcut-free ICU sepsis screener (`models/signature-clean`, rebuilt from Morrill et al. 2019 without ICU stay time, measurement counts, or missingness splits).

Whenever the hourly screener raises an alarm, this model inspects the patient's 24-hour bedside vital-sign and lab chart plus the screener's calibrated risk score and decides whether to **keep** (`"alarm"`) or **veto** (`"hold"`) the alarm, accompanied by a 1–2 sentence reason citing chart values.

## Held-out Hospital B results

The published model is `grpo-wc3-live-r1`. Training used Hospital A. The evaluation drew 3,000 Hospital B patients for each of three seeds and used the official PhysioNet 2019 utility scorer.

| Measure | Comparator | Three-policy checkpoint |
|---|---:|---:|
| Official utility vs base model veto | 0.0866 | **0.1129** |
| False alarms per patient-day vs base model veto | 4.70 | **3.60** |
| Estimated alerts per nurse per 12-hour shift vs base model veto | 5.29 | **4.12** |
| First alert in the target window vs unvetoed screener | 31.0% | **31.8%** |
| Any alert by onset plus three hours vs unvetoed screener | 80.4% | **79.4%** |
| White Circle flag rate vs two-policy checkpoint, same 200 Hospital B cases | 32% | **22%** |

The trained model scored 0.1215, 0.1311, and 0.0860 across the three seeds. I trained on Blackwell with `reset_sinks: false` and FlashAttention 4. With its default chat template, the 200-item general-skills check scored 93.0%, compared with 92.5% for the base model on the same 1× H100 setup.

## Usage & Reproduction

```bash
python3 competition/sepsis/judge_eval.py \
  --model lucy143/gpt-oss-20b-sepsis-veto \
  --seed 0 \
  --out /tmp/sepsis-eval
```

The evaluator renders the clinical prompt with `gpt-oss-multiturn.jinja` and starts the JSON decision before generation. The model repo includes that template as a separate file for clinical serving.

## Serving

The default `chat_template.jinja` is the base model's Harmony template, so the model can reason before it answers (default effort: medium). Halo's vLLM image (`halo:vllm-0.32.0-1.3.0`) turns off vLLM's built-in gpt-oss handling, so add the reasoning parser there, or the reasoning text stays in the reply:

```bash
vllm serve lucy143/gpt-oss-20b-sepsis-veto \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py \
  --reasoning-parser openai_gptoss
```

The first template I published forced an empty reasoning channel, which held arithmetic down; this template restores reasoning with no retraining.

## Intended use & limitations

- **Research demonstration only — not a medical device and not cleared for clinical care.**
- Trained on PhysioNet/CinC 2019 ICU stays (CC BY 4.0) from Hospital A; evaluated on Hospital B. No MIMIC data was used.
- In the simulated 10.8% sepsis ward, utility was 0.2747 for the three-policy checkpoint and 0.2932 for the unvetoed screener.
