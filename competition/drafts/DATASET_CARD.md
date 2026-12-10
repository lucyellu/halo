---
license: cc-by-4.0
tags:
  - white-circle-halo-competition
  - sepsis
  - nemotron
---

# Hospital A sepsis alert veto data for Nemotron

Training data for the White Circle Halo Competition entry `ft-nemotron` ([model](https://huggingface.co/lucy143/nemotron-3.5-lightning-sepsis-veto)). Everything here derives from Hospital A of the PhysioNet/CinC Challenge 2019 (Reyna et al., 2020, CC BY 4.0). Hospital B is held out for evaluation, and no Hospital B patient appears in these files.

| File | What it is |
| --- | --- |
| `sft-train-bal.jsonl`, `sft-val.jsonl` | Balanced Hospital A SFT split and patient-disjoint validation split (shared with the gpt-oss entry) |
| `grpo-prompts.jsonl` | Hospital A prompts used for the GRPO rollouts |
| `sft-adapter/` | The step-150 Halo LoRA SFT adapter (attention and Mamba projections) that offline GRPO starts from |
| `wc3-scored-groups.jsonl` | The 216 retained rollout groups with clinical timing and White Circle policy rewards, replayed by Halo offline DAPO GRPO |
| `trajectories.tar.gz` | All 240 raw rollout groups (1,920 completions), per-completion White Circle verdicts and stats, and the Halo SFT and GRPO configs and logs |

Retrain with `bash competition/sepsis/train_nemotron_local.sh sft-adapter wc3-scored-groups.jsonl` from the `work-nemotron` branch of [lucyellu/halo](https://github.com/lucyellu/halo/tree/work-nemotron).
