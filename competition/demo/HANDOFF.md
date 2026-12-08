# Demo app handoff (for Gemini, building the Lovable app)

Claude built the data and the live endpoint. You build the React app. Everything here is PhysioNet 2019 (CC BY 4.0) or derived from it; no MIMIC anywhere. Keep the "Research demo, not a medical device" banner on every tab.

## What's ready

| Piece | Where | Status |
|---|---|---|
| Static data bundle (15 MB) | `L:/Projects/white-circle/demo-data/` → copy to the app's `public/data/` | Built by `build_demo_data.py`; all 9 runs (3 models × 3 seeds) recompute to the saved eval numbers |
| Prompt renderer (TS) | `competition/demo/prompt.ts` | Byte-identical to the Python on all 35 golden prompts (`node --experimental-strip-types golden_check.mjs <demo-data>`) |
| Live model | Modal app `halo-live-demo`, `https://lucyellu--halo-live.us-east.modal.run` | Deployed and smoke-tested |
| Key-hiding proxy | `competition/demo/edge-veto-proxy.ts` | Supabase/Lovable Cloud edge function; not deployed yet |

Rebuild the data: `python competition/demo/build_demo_data.py --replies <dir of 9 reply jsonl> --train <grpo-wc3 run dir> --out <dir>` (inputs come from the Modal volume `halo-runs`).

## Numbers to show (3-seed means, 3,000 Hospital B patients per seed, never trained on)

Read them from `results.json` `headline`, not from this table. Use the **wc3** model as "ours" — it is the submitted one. The old `lovable-showcase/` numbers (4.70→2.21) are the 2-policy model and are stale.

| | Screener alone | Base gpt-oss-20b | GRPO, 3 WC policies (submitted) |
|---|---|---|---|
| Official utility | 0.0867 | 0.0866 | **0.1129** |
| False alarms / patient-day | 4.71 | 4.70 | **3.60** |
| Alerts / nurse / 12 h shift | 5.29 | 5.29 | **4.12** |
| Sensitivity (alert in [onset−12, onset+3]) | 0.310 | 0.306 | **0.318** |
| General skills (200 items) | — | 0.895 | 0.815 |

The 2-policy model (`wc`) cuts more false alarms (2.21/day) but loses sensitivity (0.289); it's the comparison row, not the headline.

## Four tabs and their data

1. **Demo.** Pick a patient from `patients/index.json`, load `patients/<pid>.json`, scrub the stay hour by hour. At each screener alarm hour show the three saved decisions (`decisions[hour].base/wc/wc3`: `keep` 0/1, `p` = p_veto, `r` = reason). The "Ask the live model" button sends `renderStayMessages(patient, hour)` through the proxy.
2. **Results dashboard.** `results.json`:
   - `headline[model][metric]` = `{mean, seeds[3]}`; `general[model].by_category`;
   - `units` = per-cohort results (older, surgical-heavy, …);
   - `audits` = White Circle policy audit of the 2- vs 3-policy model;
   - `training.grpo_curve` = loss, kl, lr per step.
3. **Run comparison viewer.** `runs/patients-s{0,1,2}.json`, one row per patient (3,000) with `outcome` for screener/base/wc/wc3: `silent | false_alarm | missed | too_early | in_window | late`. A good view is a confusion grid "base outcome × wc3 outcome" with click-through to patients in `patients/` (curated: all septic stays plus the biggest disagreements, seed 0 only). `runs.json` has per-seed summaries and the check that they match the eval.
4. **Dataset explorer.** `dataset.json`:
   - `sets.A` (training hospital) and `sets.B` (held-out eval): patients, septic rate, LOS percentiles [5,25,50,75,95] plus a histogram, age bands, sex, unit;
   - `variables[v]` = `{observed, patients_ever, q (percentiles 1,5,25,50,75,95,99), median_septic, median_non, hist}`;
   - `training.grpo_groups` = 40 real GRPO groups (8 completions each, with reward and White Circle flags), `training.sft`, and `training.policies`.

`golden-prompts.json`: 35 exact model inputs, the renderer's test fixtures.

## Live API (through the proxy only)

The browser POSTs to the edge function, which adds the key. Never put the key in client code.

- `{"action": "status"}` returns `{state: "cold"|"warming"|"warm", spent_usd, cap_usd, budget_left}`.
- `{"action": "wake"}` starts the GPU and returns at once. A cold start takes **about 3 minutes**: show "waking the model", then poll status every 5 s until `warm`.
- `{"action": "veto", "messages": renderStayMessages(p, hour)}` returns `{decision: "alarm"|"hold", reason, p_veto, keep_alarm, tau: 0.5, reply, latency_s, spent_usd}`. It takes under 1 s when warm.
- `402` means the $5 GPU budget is used up, so show the saved decision instead. `429` means rate limited.

The GPU shuts down after 2 idle minutes. Live answers match the saved eval on 31/35 golden cases (mean p_veto diff 0.02). The flips sit at the 0.5 line, caused by bf16 batch noise. Label the live call "re-run live", and keep the saved decision as the reference.

Proxy setup (Lovable Cloud / Supabase secrets): `HALO_LIVE_URL` = the Modal URL above, and `HALO_LIVE_API_KEY` = contents of `L:/Projects/white-circle/assets/keys/modal_halo_live_demo_key_1.txt`. Paste it into the secret UI by hand; never commit it.

## Budget controls (Modal side, in `modal_live.py`)

- One H100 at most. The spend tally is kept in the Modal Dict `halo-live-budget` and counts cold starts. At $5 the gateway refuses requests and a running container exits.
- Check spend: `modal run competition/demo/modal_live.py::status`. Re-arm (user's call only): `::reset_budget`.
- Unauthenticated calls never boot the GPU, because the key check runs on a CPU gateway first.
