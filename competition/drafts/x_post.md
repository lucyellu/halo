# X Post Draft (Private — DO NOT POST until final submission is public)

## Single-post version (recommended — concise, fits standard X post)

I post-trained `gpt-oss-20b` with White Circle's Halo (`ft-gpt-oss` track) to act as a clinical veto behind a clean ICU sepsis screener — cutting nurse alarm fatigue in half while improving cross-hospital utility on an unseen hospital.

Results on Hospital B (never seen in training, PhysioNet 2019 official utility):
• Screener alone (clean 2019-winner port, no time/count/missingness shortcuts): +0.105 utility, 4.84 false alarms/patient-day, 5.43 alerts/nurse/shift
• Base `gpt-oss-20b` veto: +0.105 (too timid — vetoes 0.1% of alarms)
• Halo SFT + GRPO + White Circle policies (`grpo-wc-live-r1`): **+0.135 utility** (+28%), **2.27 false alarms/patient-day (−53%)**, **2.66 alerts/nurse/shift (−51%)**, **−50% false alarms on SIRS look-alikes**, beating the screener in **72.5%** of typical ICU draws (and **92.5%** on surgical ICUs).

Two catches that mattered:
1. Running a general-skills check early revealed Halo's default `reset_sinks: true` collapsed `gpt-oss-20b` from 89.5% → 6.5% in vLLM. Switching to Blackwell FA4 (`reset_sinks: false`) restored general skills to **82.5%** (100% tools, 94% IFEval, 68% MMLU).
2. Adding White Circle's policy API to GRPO caught 22% of ungrounded veto explanations that regex missed — and boosted unseen Hospital B utility from +0.128 → **+0.135** across all 6 simulated ICU units.

Full writeup, code, model & data: [WRITEUP_URL]
@whitecircle_ai #HaloCompetition

---

## Notes before posting
- Replace `[WRITEUP_URL]` with the live public Hugging Face Space URL (e.g., `https://huggingface.co/spaces/lucy143/halo-sepsis-veto`).
- If `grpo-wc-live-r1` / `r2` (White Circle policy GRPO) becomes our final checkpoint, swap in its exact 3-seed numbers and White Circle flag-rate delta before posting.
- Copy the published X post URL (`https://x.com/<handle>/status/<id>`) into `finetune.post` in `competition/submission.yaml`.
