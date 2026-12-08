---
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

This model reads an ICU chart excerpt when a tabular screener raises an hourly alert. It returns an alarm or hold decision and a brief reason grounded in the chart. Training adapts attention and Mamba projections using Halo supervised fine-tuning on Hospital A data, then applies offline DAPO GRPO using clinical timing and White Circle policy scores.

The base model averaged 0.0857 on the official PhysioNet 2019 utility scorer across three 3,000-patient Hospital B draws. Its 200-item general-skills score was 94.5%. Trained results are pending. The underlying data and evaluation are retrospective.

```bash
python3 competition/sepsis/judge_eval.py --model MODEL_PATH --trust-remote-code   --mamba-fp32 --chat-template "" --seed 0 --out /tmp/nemotron-eval
```
