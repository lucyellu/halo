# Submission (Private Draft)

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Best-use tracks: `modal`, `white-circle`
- Team lead: `@lucyellu`
- Branch of the public fork that holds the final code: `work-nemotron`

## What changed and why

Tabular ICU sepsis screeners catch early sepsis by firing heavily on non-septic SIRS look-alikes, causing severe alarm fatigue (~5.4 alerts per ICU nurse per 12-hour shift). We built a shortcut-free hourly LightGBM screener (`models/signature-clean`, adapted from Morrill et al. 2019 without ICU stay time, measurement counts, or missingness splits) and post-trained `unsloth/gpt-oss-20b-BF16` with Halo 1.3.0 (LoRA SFT + offline DAPO GRPO combining clinical reward v6 with White Circle reason-quality policies) as an hourly clinical veto behind it. Training exclusively on Hospital A with live attention sinks (`reset_sinks: false` + Blackwell FA4) prevents the vLLM general-skills collapse caused by neutralized sinks (0.065 → 0.825) and raises unseen Hospital B official utility by +28% while cutting nurse alert burden in half.

## Result

- **Headline (3-seed `judge_eval.py`, 3,000 fresh Hospital B patients/seed, 1× H100 vLLM greedy, ~11.6 min/seed):** official utility **+0.0866 ± 0.0262** (base `gpt-oss-20b` veto) → **+0.1160 ± 0.0015** (`grpo-wc-live-r1` veto, **+33.9% relative gain**, beating base on **3/3 seeds**: s0 `0.1028 → 0.1177`, s1 `0.1007 → 0.1156`, s2 `0.0564 → 0.1148`).
- **Alert fatigue reduction (3-seed mean):** false alarms/patient-day `4.70 → 2.21` (**−53.1%**); alerts/nurse/12h shift `5.29 → 2.61` (**−50.7%**); SIRS look-alike false alarms `5.82 → 2.88` FA/patient-day (**−50.5%**); real-mix veto precision **96.5%** (100% JSON parse).
- **Full Hospital B M-sample (reweighted to 5.7% mix) & 6 simulated ICU wards (200 draws × 500 pts):** M-sample utility `+0.1052 → +0.1348` (**+28.0%**); typical B `+0.0899 → +0.1306` (72.5% wins), older `+0.1058 → +0.1353`, younger `+0.0805 → +0.1014`, surgical-heavy `+0.0352 → +0.1209` (92.5% wins), medical-heavy `+0.1127 → +0.1317`, flu season (10.8% septic) `+0.2928 → +0.2266`.
- **White Circle policy audit (200 unseen Hospital B patients, 600/600 checks scored, 0 errors):** policy violations dropped `17.0% → 14.0%` vs reward-only GRPO (`0.0%` contradictions; kept-alarm flags `5.0%` vs `9.6%` base).
- **General-skills check (`eval/general_check.py`, 200 items, seed 0):** `89.5% → 82.5%` (tools `100%`, IFEval `94%`, MMLU `68%` vs base `62%`, arithmetic `68%`).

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
