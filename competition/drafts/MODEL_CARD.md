---
license: openmdw-1.1
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
tags:
  - white-circle-halo-competition
  - halo
  - nemotron
  - sepsis
datasets:
  - lucy143/halo-sepsis-veto-training
---

# Nemotron 3.5 Lightning Sepsis Alert Veto

Private draft for the White Circle Halo Competition (`ft-nemotron`).

Base model from NVIDIA. The trained weights use the [OpenMDW License Agreement 1.1](https://raw.githubusercontent.com/OpenMDW/OpenMDW/refs/heads/main/1.1/LICENSE.OpenMDW-1.1).

This model reads an ICU chart excerpt when a tabular screener raises an hourly alert. It returns an alarm or hold decision and a brief reason grounded in the chart. Training adapts attention and Mamba projections using Halo supervised fine-tuning on Hospital A data, then applies offline DAPO GRPO using clinical timing and White Circle policy scores.

On three 3,000-patient Hospital B draws, official PhysioNet 2019 utility averaged 0.0857 for base Nemotron and 0.0743 for the trained model. The share of septic patients alerted by onset plus three hours fell from 80.0% to 51.6%. The 200-item general-skills score moved from 94.5% to 94.0%. The checkpoint remains a private experiment.

```bash
python3 competition/sepsis/judge_eval.py --model MODEL_PATH --trust-remote-code   --mamba-fp32 --chat-template "" --seed 0 --out /tmp/nemotron-eval
```
