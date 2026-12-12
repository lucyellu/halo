# Submission: Qualm

Qualm: a second reader for ICU sepsis alarms, built on gpt-oss-20b with Halo.

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16`
- Best-use tracks: `modal`, `white-circle`, `nebius`, `openrouter`, `firecrawl`, `lovable` (see [`submission.yaml`](submission.yaml) under `partner_tracks`).
- Team lead: `@lucyellu`
- Branch of the public fork that holds the final code: `work`

## What changed and why

I post-trained `unsloth/gpt-oss-20b-BF16` with Halo 1.3.0 LoRA SFT and offline DAPO GRPO to keep or veto hourly alarms from a LightGBM sepsis screener. The screener excludes ICU stay time, measurement counts, and missingness splits. White Circle scored whether each response cites a real chart value, agrees with its decision, and avoids vetoes that ignore severe organ dysfunction or shock. Training used Hospital A with live attention sinks on Blackwell. I evaluated the merged `grpo-wc3-live-r1` checkpoint on held-out Hospital B.

## Results

- **Official utility** rose from **0.0866 to 0.1129** across three 3,000-patient draws covering **7,750 unique Hospital B patients**. Per seed, the base veto and trained veto scored **0.1028 → 0.1215**, **0.1007 → 0.1311**, and **0.0564 → 0.0860**.
- **Alert burden** fell from **4.70 to 3.60** false alarms per patient-day and from **5.29 to 4.12** estimated alerts per nurse per shift. Compared with the unvetoed screener, first alerts in the target window rose **31.0% → 31.8%** and any alert by onset plus three hours fell **80.4% → 79.4%**.
- **White Circle policy audit** flagged **32% → 22%** of responses from the two-policy and three-policy models on the same 200 Hospital B cases. Shock-policy flags fell **18% → 11%**.
- **Paired Hospital B replay.** On 3,142 stays, the veto reduced false alarms **4.566 → 3.665** per non-septic patient-day at similar timely-alert rates. At similar false-alarm rates, timely alerts rose **77.2% → 82.2%**. Both higher-threshold comparators were calibrated in five folds. [Paired estimates and intervals](reproduction/paired-hospital-b.json)

## Reproduce

Use the [reproduction bundle](reproduction/README.md) to audit the saved results on CPU or run all three seeds with the pinned public weights on one H100. The manifest's seed-0 pair is the shorter competition run. Replay GRPO from the original SFT adapter and scored groups in the pinned Halo Blackwell image.

The [Hugging Face Jobs rerun](results/judge-eval/hf-h200-three-seed.json) matched the screener on all three seeds and improved mean utility from 0.0865 to 0.1142 on one H200.

See the [White Circle alert replay](reproduction/whitecircle-case.md) and the [blinded explanation audit](reproduction/partner-audit.md) for the case-level partner evidence.

## What it builds on

PhysioNet/CinC Challenge 2019 and its official scorer, Morrill et al.'s sepsis feature design, `unsloth/gpt-oss-20b-BF16`, and `cais/mmlu` for the knowledge check.

## Limits

Retrospective evaluation and estimated alert burden. The six stress tests resample Hospital B stays. Utility fell from **0.2932** to **0.2747** in the simulated 10.8% sepsis surge. The eICU demo check measured data coverage only. The first chat template I published forced an empty reasoning channel and held arithmetic down. The base model's template restores it with no retraining: general skills score **93.0%**, against **92.5%** for the base model. The policy audit balanced cases by the three-policy model's decision.

## Acknowledgment

- Rules read and accepted by: @lucyellu, 2026-12-02
