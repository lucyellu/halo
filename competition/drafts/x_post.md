# X Post Draft (Private — DO NOT POST until final submission is public)

## Single-post version (recommended — concise, fits standard X post)

I post-trained `gpt-oss-20b` with White Circle's Halo (`ft-gpt-oss` track) as a clinical veto behind a shortcut-free ICU sepsis screener — cutting nurse alarm fatigue in half while boosting unseen-hospital utility by +34%.

3-seed results on unseen Hospital B (3,000 fresh ICU patients/seed, PhysioNet 2019 official score):
• Base `gpt-oss-20b` veto: `+0.0866 ± 0.0262`, 4.70 false alarms/patient/day, 5.29 alerts/nurse/12h shift (vetoes only 0.1%)
• Halo SFT + GRPO + White Circle policies: **`+0.1160 ± 0.0015` (+33.9%, won 3/3 seeds)**, **2.21 false alarms/patient/day (−53%)**, **2.61 alerts/nurse/12h shift (−51%)**, **96.5% veto precision**, **11.6 min** on 1× H100.

Two engineering catches that made it work:
1. Our general-skills sanity check caught Halo's default `reset_sinks: true` collapsing `gpt-oss-20b` from 89.5% → 6.5% in vLLM. Switching to Blackwell FA4 (`reset_sinks: false`) restored general skills to **82.5%** (100% tools, 94% IFEval, 68% MMLU vs 62% base).
2. Adding White Circle's Policy API into GRPO cut held-out Hospital B explanation violations from 17% → 14% (0% contradictions) — and lifted full Hospital B M-sample utility from +0.128 → **+0.135** across all 6 simulated ICU wards.

Full writeup, code, model & data: [WRITEUP_URL]
@whitecircle_ai #HaloCompetition

---

## Notes before posting
- Replace `[WRITEUP_URL]` with the live public Hugging Face Space URL (e.g., `https://huggingface.co/spaces/lucy143/halo-sepsis-veto`).
- If `grpo-wc-live-r1` / `r2` (White Circle policy GRPO) becomes our final checkpoint, swap in its exact 3-seed numbers and White Circle flag-rate delta before posting.
- Copy the published X post URL (`https://x.com/<handle>/status/<id>`) into `finetune.post` in `competition/submission.yaml`.
