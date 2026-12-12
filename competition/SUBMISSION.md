# Sepsis alert veto with Nemotron 3.5 Lightning

White Circle Halo Competition submission. Track `ft-nemotron`, branch `work-nemotron` of [lucyellu/halo](https://github.com/lucyellu/halo/tree/work-nemotron), team lead @lucyellu. Best-use tracks: Modal, White Circle, Nebius Token Factory.

Writeup: https://huggingface.co/spaces/lucy143/halo-nemotron-sepsis-veto · Model: https://huggingface.co/lucy143/nemotron-3.5-lightning-sepsis-veto · Training data: https://huggingface.co/datasets/lucy143/halo-nemotron-sepsis-veto-training

## What I did

An hourly ICU sepsis screener (LightGBM on signature features, trained on Hospital A) raises an alarm when a patient's risk crosses its threshold. NVIDIA Nemotron 3.5 Lightning 30B A3B reads the chart behind each alarm and answers `{"decision": "alarm" | "hold", "reason": ...}`. The alarm is vetoed when the model's first-token probability of `hold` is at least `--tau`.

1. **Halo LoRA SFT** (Halo 1.3.0, one B200): rank-32 adapters on the attention (`q/k/v/o_proj`) and Mamba (`in_proj`, `out_proj`) projections, on balanced Hospital A charts; the step-150 checkpoint was kept.
2. **Rollouts and scoring.** The SFT model sampled 8 answers for each of 1,600 Hospital A alarms (half true, half false). 240 groups were selected, mostly ones whose answers disagreed. Each answer got a clinical timing reward, and White Circle checked all 1,920 against three policies: the veto reason cites no chart value, the reason contradicts the decision, and the veto ignores severe organ dysfunction or shock. 216 groups had reward spread and were kept.
3. **Halo offline DAPO GRPO** on those groups (108 steps), merged into the SFT starting point.

Hospital B (a different hospital system, 20,000 patients) is never used for training.

## Results on held-out Hospital B

Official PhysioNet/CinC 2019 normalized utility, 3,000 patients per draw, `--tau 0.6` for both models.

| Draw | Screener alone | Screener + base Nemotron | Screener + trained Nemotron |
| --- | ---: | ---: | ---: |
| Seed 0 | 0.1033 | 0.1037 | **0.1204** |
| Seed 1 | 0.1006 | 0.1000 | **0.1318** |
| Seed 2 | 0.0561 | 0.0566 | **0.1087** |
| Seed 3 (fresh) | 0.1001 | 0.1007 | **0.1462** |
| Seed 4 (fresh) | 0.1353 | 0.1338 | **0.1567** |
| Mean | 0.0991 | 0.0990 | **0.1328** |

Over the five draws the trained veto cut false alarms from 4.69 to 3.09 per patient-day (−34%). The share of septic patients alerted by onset plus three hours moved from 80.7% to 76.9%. Valid JSON rose from 26% to 100%; base Nemotron's unparseable answers keep the alarm, so the base pipeline behaves like the screener alone. The 200-item general-skills check moved from 94.5% to 94.0%.

**How 0.6 was chosen.** The first evaluation used `--tau 0.5`. The trained model's veto probabilities cluster between 0.5 and 0.68, so at 0.5 it vetoed most alarms: utility 0.0743 against 0.0857 for base, with alerts by onset plus three hours down to 51.6%. Rescoring the saved replies of seeds 0 to 2 (`competition/sepsis/rescore_tau.py`) showed every threshold from 0.55 to 0.68 beating base, best at 0.6 ([sweep](results/nemotron/tau-sweep-s0-s2.txt)). Because 0.6 was picked on those draws, seeds 3 and 4 were run afterwards on fresh patients on one Hugging Face Jobs H200, and the trained veto won both.

## Reproduce a draw

```bash
python3 competition/sepsis/judge_eval.py --model lucy143/nemotron-3.5-lightning-sepsis-veto \
  --trust-remote-code --mamba-fp32 --chat-template "" --tau 0.6 --seed 3 --out /tmp/nemotron-trained-s3
python3 competition/sepsis/judge_eval.py --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --trust-remote-code --mamba-fp32 --chat-template "" --tau 0.6 --seed 3 --out /tmp/nemotron-base-s3
```

On one H200 each draw takes 12 to 17 minutes. Retraining: `bash competition/sepsis/train_nemotron_local.sh <SFT_ADAPTER_DIR> <SCORED_GROUPS_JSONL>` with the adapter and scored groups from the training dataset. Per-draw summaries are in [results/nemotron](results/nemotron/).

If something fails: serve Nemotron with vLLM's `--trust-remote-code --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3`, keep `reset_sinks: false` for any gpt-oss run in this repo, and set `HF_TOKEN` if a model or dataset download fails with a rate-limit or access error.

## Limitations

Retrospective replay of PhysioNet/CinC 2019 ICU data, not a prospective study and not a medical device. On seed 4 the trained veto alerted 72.6% of septic patients by onset plus three hours against 80.5% for the screener; the gain in utility comes with some missed early alerts. The threshold is a single global value.

## Platforms used

- **Modal** ran the Halo SFT and offline GRPO jobs on B200, the rollouts and the seed 0 to 2 evaluations on H200, and the checkpoint upload to Hugging Face: $16.53 plus about $0.05 of CPU.
- **White Circle** scored 1,920 completions across 240 groups against three policies; 216 groups went to offline GRPO.
- **Nebius Token Factory** served base Nemotron 3.5 Lightning for the zero-shot model screen that chose the candidates: 110 calls, $0.026.
- **Hugging Face** hosts the model, training data and writeup, and ran the fresh-draw evaluations (seeds 3 and 4, base and trained) on Jobs H200: about $6.

## Acknowledgment

- Rules read and accepted by @lucyellu on 2026-12-02.
