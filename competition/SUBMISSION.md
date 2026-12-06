# Submission (Private Draft)

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16`
- Best-use tracks: `modal`, `white-circle`
- Team lead: `@lucyellu`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Tabular ICU sepsis screeners catch early sepsis by firing heavily on non-septic SIRS look-alikes, causing severe alarm fatigue (~5.4 alerts per ICU nurse per 12-hour shift). We built a shortcut-free hourly LightGBM screener (`models/signature-clean`, adapted from Morrill et al. 2019 without ICU stay time, measurement counts, or missingness splits) and post-trained `unsloth/gpt-oss-20b-BF16` with Halo 1.3.0 (LoRA SFT + offline DAPO GRPO combining clinical reward v6 with White Circle reason-quality policies) as an hourly clinical veto behind it. Training exclusively on Hospital A with live attention sinks (`reset_sinks: false` + Blackwell FA4) prevents the vLLM general-skills collapse caused by neutralized sinks (0.065 → 0.825) and raises unseen Hospital B official utility by +28% while cutting nurse alert burden in half.

## Result

- **Headline (Hospital B M-sample, natural 5.7% mix, 1× H100 vLLM greedy, seed 0):** official utility **+0.1052** (base `gpt-oss-20b` veto) → **+0.1348** (`grpo-wc-live-r1` veto, **+28.0%** over screener alone `+0.1053` and +0.0073 over reward-only GRPO `+0.1275`). *(Round 2 check and 3-seed `judge_eval.py` pending before `final_review: true`.)*
- False alarms / patient-day: 4.83 → **2.27** (−53.1%); alerts / nurse / shift (typical B): 5.42 → **2.66** (−51.0%); SIRS look-alike false alarms: 5.82 → **2.90** FA/patient-day (−50.3%); veto precision **85.2%** (100% JSON parse).
- Simulated ICU units (200 draws × 500 pts, base → `grpo-wc-live-r1`): typical B +0.0899 → **+0.1306** (72.5% wins), older +0.1058 → **+0.1353** (69.0%), younger +0.0805 → **+0.1014** (60.5%), surgical-heavy +0.0352 → **+0.1209** (92.5%), medical-heavy +0.1127 → **+0.1317** (61.0%), flu season (10.8% septic) +0.2928 → +0.2266.
- General-skills check (`eval/general_check.py`, 200 items, seed 0): 0.895 → **0.825** (tools 1.00, IFEval 0.94, MMLU 0.68, arithmetic 0.68).

## How to reproduce

```bash
python competition/sepsis/judge_eval.py --model <MODEL_PATH> --seed 0 --out /tmp/sepsis-eval
```

Runs on 1× H100 in ~12–13 minutes (3,000 fresh distinct Hospital B patients via `sample_unit`, pinned pure-NumPy screener, vLLM inference, vendored official 2019 Challenge scorer).

## What it builds on

- PhysioNet/CinC Challenge 2019 sepsis dataset (Reyna et al., 2020, CC BY 4.0) and vendored `evaluate_sepsis_score.py`
- Morrill et al. (2019), signature-based sepsis features (stripped of time/count/missingness shortcuts)
- `unsloth/gpt-oss-20b-BF16` (BF16 mirror of `openai/gpt-oss-20b`, Apache 2.0)
- `cais/mmlu` (MIT) for the knowledge slice of `eval/general_check.py`

## Limits

Retrospective ICU data only (not validated for clinical use). Aggressive vetoing loses utility in extreme prevalence surges (simulated 10.8% flu season, −0.0666 vs screener; gentler 60/40 GRPO keeps positive wins in all 6 units with smaller alert reduction). No-reasoning SFT lowers mental arithmetic accuracy (1.00 → 0.68) while keeping tools (1.00), IFEval (0.94), and MMLU (0.68) intact or higher.

## Acknowledgment

- Rules read and accepted by: @lucyellu, 2026-12-02
