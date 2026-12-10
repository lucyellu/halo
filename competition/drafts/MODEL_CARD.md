---
license: openmdw-1.1
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
tags:
  - white-circle-halo-competition
  - halo
  - nemotron
  - sepsis
---

# Nemotron 3.5 Lightning Sepsis Alert Veto

Entry for the White Circle Halo Competition (`ft-nemotron`).

Base model from NVIDIA. The trained weights use the [OpenMDW License Agreement 1.1](https://raw.githubusercontent.com/OpenMDW/OpenMDW/refs/heads/main/1.1/LICENSE.OpenMDW-1.1).

This model reads an ICU chart excerpt when a tabular screener raises an hourly alert. It returns an alarm or hold decision and a brief reason grounded in the chart. Training adapts attention and Mamba projections using Halo supervised fine-tuning on Hospital A data, then applies offline DAPO GRPO using clinical timing and White Circle policy scores.

The evaluator vetoes an alert when the model's first-token probability of `hold` is at least `--tau`, set to 0.6 for both models. On five 3,000-patient Hospital B draws, official PhysioNet 2019 utility averaged **0.1328** with this model against 0.0990 for base Nemotron, and the trained model won every draw. False alarms fell from 4.69 to 3.09 per patient-day. The share of septic patients alerted by onset plus three hours moved from 80.7% to 76.9%. The 200-item general-skills score moved from 94.5% to 94.0%.

The threshold was chosen on draws 0 to 2 after a first evaluation at 0.5 vetoed too many alerts (utility 0.0743). Draws 3 and 4 were run afterwards on fresh patients: 0.1462 vs 0.1007 and 0.1567 vs 0.1338. Details and per-draw results: [writeup](https://huggingface.co/spaces/lucy143/halo-nemotron-sepsis-veto), [training data](https://huggingface.co/datasets/lucy143/halo-nemotron-sepsis-veto-training), [code](https://github.com/lucyellu/halo/tree/work-nemotron/competition).

This is a research model on retrospective PhysioNet/CinC 2019 data, not a medical device.

```bash
python3 competition/sepsis/judge_eval.py --model lucy143/nemotron-3.5-lightning-sepsis-veto \
  --trust-remote-code --mamba-fp32 --chat-template "" --tau 0.6 --seed 0 --out /tmp/nemotron-eval
```
