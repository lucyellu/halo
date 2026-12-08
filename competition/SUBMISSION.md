# Sepsis alert veto with Nemotron 3.5 Lightning

Private draft for the White Circle Halo Competition. Track `ft-nemotron`, branch `work-nemotron`, team lead @lucyellu.

## What we tested

We adapted NVIDIA Nemotron 3.5 Lightning 30B A3B to review alerts from an hourly ICU sepsis screener. Halo 1.3.0 supervised fine-tuning updates LoRA adapters on the attention and Mamba projections using Hospital A. The second stage selects SFT rollout groups, scores them with three White Circle policies and a clinical timing reward, then replays the scored groups in offline DAPO GRPO. Hospital B is held out for evaluation.

## Measured baseline

| Hospital B draw | Patients | Screener + base Nemotron utility | Valid JSON |
| --- | ---: | ---: | ---: |
| Seed 0 | 3,000 | 0.1034 | 26.1% |
| Seed 1 | 3,000 | 0.0963 | 27.0% |
| Seed 2 | 3,000 | 0.0574 | 26.9% |
| Mean | | 0.0857 | 26.7% |

The base model scored 94.5% on the 200-item general-skills check. The comparison with the trained model is pending. The evaluator keeps the screener alarm if the model output cannot be parsed.

## Reproduce the baseline

```bash
python3 competition/sepsis/judge_eval.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --trust-remote-code --mamba-fp32 --chat-template "" --seed 0 --out /tmp/nemotron-base
```

Run once per seed on one H200. The recorded runs took approximately 18–20 minutes per seed. The results are retrospective alert-policy simulations on PhysioNet/CinC 2019 ICU data.

## Platforms used

- **Modal** hosted the H200 baseline evaluations and the B200 Halo supervised fine-tuning job. The offline GRPO run and trained-model validation are in progress.
- **White Circle** scored 1,920 completions across 240 groups for grounding, decision consistency and severe-shock safety. The scoring script retained 216 groups for offline GRPO.

## Acknowledgment

- Rules read and accepted by @lucyellu on 2026-12-02.
