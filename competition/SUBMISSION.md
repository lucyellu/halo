# Sepsis alert veto with Nemotron 3.5 Lightning

Private draft for the White Circle Halo Competition. Track `ft-nemotron`, branch `work-nemotron`, team lead @lucyellu.

## What we tested

We adapted NVIDIA Nemotron 3.5 Lightning 30B A3B to review alerts from an hourly ICU sepsis screener. Halo 1.3.0 supervised fine-tuning updates LoRA adapters on the attention and Mamba projections using Hospital A. The second stage selects SFT rollout groups, scores them with three White Circle policies and a clinical timing reward, then replays the scored groups in offline DAPO GRPO. Hospital B is held out for evaluation.

## Held-out Hospital B results

| Hospital B draw | Patients | Screener + base Nemotron utility | Screener + trained Nemotron utility |
| --- | ---: | ---: | ---: |
| Seed 0 | 3,000 | 0.1034 | 0.0735 |
| Seed 1 | 3,000 | 0.0963 | 0.0682 |
| Seed 2 | 3,000 | 0.0574 | 0.0813 |
| Mean | | 0.0857 | 0.0743 |

Valid JSON rose from 26.7% to 100%, and false alarms fell from 4.68 to 0.78 per patient-day. The share of septic patients alerted by onset plus three hours fell from 80.0% to 51.6%. The general-skills score moved from 94.5% to 94.0% on 200 items. The evaluator keeps a screener alarm if the model output cannot be parsed.

The lower utility and fewer alerts for septic patients leave this checkpoint as a private experiment.

## Reproduce a draw

```bash
python3 competition/sepsis/judge_eval.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --trust-remote-code --mamba-fp32 --chat-template "" --seed 0 --out /tmp/nemotron-base
```

Use the same command with the merged GRPO checkpoint path and a separate output directory to evaluate the trained model. On one H200 the recorded base runs took 18–20 minutes per seed and the trained runs took 16–17 minutes per seed. These results use retrospective PhysioNet/CinC 2019 ICU data.

## Platforms used

- **Modal** hosted the H200 evaluations and rollouts and the B200 Halo supervised fine-tuning and offline GRPO jobs.
- **White Circle** scored 1,920 completions across 240 groups for grounding, decision consistency and severe-shock safety. The scoring script retained 216 groups for offline GRPO.

## Acknowledgment

- Rules read and accepted by @lucyellu on 2026-12-02.
