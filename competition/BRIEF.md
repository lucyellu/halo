# White Circle Halo Competition — Brief

Plan doc: https://claude.ai/artifact/63K47gnaLM6f6iZNXuL6aD · Working across PC and phone: [WORKFLOW.md](WORKFLOW.md)

Gathered 2026-12-01. Official source: https://whitecircle.com/halo/competition (+ `/terms.md`).
Secondary coverage (Luma, AGI Hunt, Kongchang) is outdated — ignore its numbers.

## Key dates
- Dec 1: start (today)
- **Dec 10, 11:59 PM CET: submissions close** (= Dec 10, 2:59 PM US Pacific). No pushes after.
- Dec 11–17: reruns + judging. Dec 18: winners.

## Prizes
- Overall: $30k / $15k / $10k
- Every track: $5k / $3k / $1k + a partner special prize
- Can enter several tracks; one team per track per person; teams of 1–4.

## Tracks (22)
**Optimization**: "make Halo faster/leaner on X". X is gpt-oss, Gemma, Mistral, Inkling, Nemotron, Muse, or HF.
- Scored by White Circle rerunning on its own hardware. Ranked per hardware type: H100/H200/B200/B300/RTX 6000 PRO.
- Categories: data-processing, tokenization, sft-step-time, async-rl, weight-sync, other.
- SFT step-time: seq 1k–32k (plus 64k/128k for long-context), batch 1 and max batch, at least 3 repeats, same seed.

**Post-training**: "use Halo to post-train X on a task of your choice". Same model list as optimization.
- Scored by running your `eval_command` on the base model and on yours, with 3 seeds.

**Best-use** (judged): Modal, Baseten, Nebius Token Factory, Firecrawl, OpenRouter, Lovable, White Circle (RL agent with WC scoring trajectories), AWS best overall.

## Hard constraints
- Rerun budget: about **30 min total on a single node**, public Halo image, no tokens, no installs during the rerun.
- Leaderboard is provisional. Final results include **hidden data**, so don't overfit the eval.
- Ties go to the earlier submission.

## Submission mechanics
1. `curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh -o setup.sh && bash setup.sh`
   This forks Halo and creates a work branch from the `competition` branch. Every branch must descend from it.
2. Fill in `competition/submission.yaml` and `SUBMISSION.md`. The last commit on the named branch is judged; set `final_review: true`.
3. Before the cutoff:
   - make the fork public
   - make the HF model and datasets public
   - publish the writeup (HF Space or Lovable)
   - for post-training tracks, post on X
4. PRs don't count as submissions.

## Halo
- `pip install whitehalo && whitehalo doctor && whitehalo setup`
- Docker images: `public.ecr.aws/whitecircle/halo:hopper` (H100/H200) and `:blackwell` (B200/B300)
- Supports SFT, DPO, KTO, GRPO, async multi-turn RL (vLLM/SGLang), and FSDP2/TP/EP/CP/PP.
- Docs: https://whitecircle.com/halo/docs

## Our status (Dec 1)
- Accepted, solo. GPUs come from competition credits only.
- Credits tracker: https://claude.ai/artifact/KMvQgAENGaHQo9CEsSrp1C. **Claim by Dec 4.**

## Proposed entry: Sepsis early-warning GRPO (from ai-research/hindsight)
- Track: Best Hugging Face post-training (Qwen3, "any HF model"). Gemma is an alternative if we want a less crowded track.
- Data: PhysioNet Challenge 2019 (open). Already staged in `hindsight/data/derived/sepsis-A`:
  - 648 train / 73 dev pairs (set A)
  - 388 test pairs (set B, a different hospital system)
- Reward: the points table already written in hindsight:
  - catch +10/+6, miss -10
  - false workup -3, false treat -6, false escalate -10
  - recheck-on-septic -5
- Bars to beat:
  - untuned Qwen3-4B: pairwise AUC 0.56–0.60
  - no-LLM regression: AUC 0.71 at onset
- Eval command: pairwise AUC plus points on a held-out slice. It must fit the 30-min rerun, and the final scoring uses hidden data.
- Starting code: `ai-research/hindsight/qualia/sepsis-grpo/grpo_sepsis.py`. It uses TRL GRPO with LoRA and colocated vLLM, and has two custom rewards: points and Brier.
- Halo gaps (from the docs, Dec 2):
  - Online GRPO has no custom Python reward hook. Its rewards are built-in YAML sources only (accuracy, format, judge, reward_model, whitecircle).
  - vLLM must run as a separate server on its own GPUs; colocated mode is refused. So we need at least 2 GPUs.
  - Qwen3-4B-Instruct-2507 is the validated GRPO recipe model; Qwen3-8B isn't named.
- Plan: add a `python` reward source (`module:function`) to `halo/rewards/terms.py` in our fork. Port the points and Brier rewards to it. Run on 2×H100 (Modal).
- Fallback: offline GRPO, which takes precomputed rewards and runs on 1 GPU.
- Not documented: whether `eval_command` can use vLLM. Assume HF generate, and ask in Discord.
- Don't publish `hindsight/.env` (it contains an API key); revoke that key. Don't publish any MIMIC data.

## Where we are (Dec 5, 15:00 UTC): pick up here

**Dec 12, template fix published to the model repo only (user approved).** `chat_template.jinja` in `lucy143/gpt-oss-20b-sepsis-veto` is now the base Harmony file (HF commit 9a8c0322; `gpt-oss-multiturn.jinja` unchanged). Base on the same Modal H100 setup (base Harmony template, default reasoning, reasoning parser): 0.925 overall, arithmetic 1.00, IFEval 0.96, knowledge 0.74, tools 1.00 ([results/repair/step0b-base](results/repair/step0b-base)); shipped 0.93. Published Dec 12 with the user's OK: writeup Space (commit 0d1879c0), model card with a Serving section (843d15ae), submission.yaml metric 0.925 -> 0.930 and limitations, SUBMISSION.md, root README, pushed to public `work` (a2f61301, which also adds the step-0b results), and the Lovable app's /results chart and /about text (republished). Nemotron's `chat_template.jinja` is byte-identical to NVIDIA's base template and defaults to `enable_thinking=True`, so it does not have this problem. Repair spend about $3.15 in total.

**Dec 12 step 0b: the template alone fixes it, no training (Modal 1x H100, about $2.00 with the swap check; total repair spend about $2.80 of $5).** The shipped weights served with the base model's own Harmony template ([competition/sepsis/gpt-oss-base-harmony.jinja](sepsis/gpt-oss-base-harmony.jinja), the `unsloth/gpt-oss-20b-BF16` hub file verbatim), no reasoning setting (defaults to medium), Halo's `openai_gptoss` reasoning parser, default 1,024 max tokens: 0.93 overall, arithmetic 1.00, IFEval 0.98, knowledge 0.74, tools 1.00 (no empty replies; 3 knowledge items hit the token cap). Base as-is is 0.90; shipped as-is 0.815 (Dec 6, H100). Results in [results/repair/step0b](results/repair/step0b). Steps 1-3 (training) are not needed and were not run. Veto path: `judge_eval.py` renders its prompt from its own multiturn template without touching the tokenizer's template (checked with a tokenizer that raises on use), on all three backends. Seed 0 with the template swapped in vs a control run of the same weights and code: not byte-identical, because vLLM is not run-to-run deterministic here. The swap moved 150 of 24,361 decisions, less than a same-template rerun did vs Dec 6 (250). Utility 0.1224 vs 0.1212 control, false alarms 3.649 vs 3.648 per patient-day, parse 1.0, 687 s vs 694 s ([results/repair/template-swap/comparison.json](results/repair/template-swap/comparison.json)). **Prepared, not published (needs the user's OK):** replace `chat_template.jinja` in `lucy143/gpt-oss-20b-sepsis-veto` with the base Harmony file (`gpt-oss-multiturn.jinja` stays). `stage_hf_model_and_data` in `modal_port_veto.py` now uploads it, so a re-stage keeps the fix. Serving note: on the Halo vLLM image a plain serve also needs `--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss`, or the reasoning text stays in `content`. If published, the writeup's general-skills line (89.5% to 81.5%) and submission.yaml's general-check metric (0.815) could move to 0.93, also the user's call.

**Dec 12 arithmetic repair, step 0 done (HF Jobs, 1x A100, about $0.82; Modal $0).** `eval/general_check.py`, seed 0, results in [results/repair/step0](results/repair/step0). Shipped as-is (its published multiturn template, which forces an empty analysis channel): 0.84 overall, arithmetic 0.68, IFEval 0.96, knowledge 0.72, tools 1.00. Shipped with "Reasoning: high" (Harmony template, `chat_template_kwargs.reasoning_effort=high`, Halo's `openai_gptoss` reasoning parser, 4,096 max tokens): arithmetic 0.98, IFEval 0.90, knowledge 0.74, tools 0.20 (40 of 50 tool replies came back with empty `content`, a serving-format effect), 0.705 overall. Base, same as-is setup: 0.90, arithmetic 1.00. On A100 the as-is numbers differ slightly from the Dec 6 H100 run (0.815, arithmetic 0.62). The step-0 gate (arithmetic at least 0.85 with reasoning on) passes. Steps 1-2 are built but not run: `competition/sepsis/build_repair_sft.py` (400 sepsis instant-JSON rows plus 300 math and 100 QA rows that reason in `thinking`), `competition/sepsis/gpt-oss-multiturn-thinking.jinja` (sepsis rows render byte- and token-identical to `gpt-oss-multiturn.jinja`, checked on all 400), and `modal run competition/modal_port_veto.py::repair` (LoRA on merged `grpo-wc3-live-r1`, live sinks, FA4, lr 1e-5, 80 steps on B200, then merge, sink provenance, general_check and seed-0 judge_eval). **Open decision:** the published model's `chat_template.jinja` is the no-reasoning multiturn template, so a default serve can never reason. The repaired model would have to ship a template that lets it choose (for example the base Harmony template). `judge_eval.py` passes its own multiturn template, so the veto path is unaffected. Budget: $5 through the step-3 gate, $10 cap for step 4 (needs the user's go-ahead), go/no-go Sat Dec 12 6 PM PT. The public fork, Spaces, HF model repo and submission.yaml are untouched.

**Dec 10 second entry: ft-nemotron.** Branch `work-nemotron` (worktree `../halo-nemotron`) is pushed to the public fork as its own submission (commit 2a4be884, `final_review: true`, partner_tracks modal, white-circle, nebius). `work` (gpt-oss) is unchanged. The trained Nemotron lost at `--tau 0.5` because it vetoed most alarms; its P(hold) sits between 0.5 and 0.68. A CPU rescore of saved replies picked 0.6 on seeds 0-2, and fresh seeds 3-4 on HF Jobs H200 confirmed it. Five-draw utility is 0.1328 vs 0.0990 base (wins 5/5), false alarms 4.69 to 3.09 per patient-day, alerted by onset + 3h 80.7% to 76.9%. Public: model `lucy143/nemotron-3.5-lightning-sepsis-veto`, data `lucy143/halo-nemotron-sepsis-veto-training`, Space `lucy143/halo-nemotron-sepsis-veto`. Spend: HF about $6, Modal CPU cents. **Left:** the user posts `../halo-nemotron/competition/drafts/x_post.md` on X, puts the URL in `finetune.post` on `work-nemotron`, and pushes to `public` again before Dec 13, 23:59 PT.

**Dec 9 partner-prize evidence.** The Space draft includes one Hospital B replay illustrating the third White Circle policy and a one-H100 Modal verification summary. The [Nebius and OpenRouter pilot](reproduction/partner-audit.md) used 56 calls costing about $0.008 total. It includes four synthetic control pairs based on the three Firecrawl extracts. Both judges assigned more grounding passes to the trained model, but they disagreed often and had different control accuracy. No new GPU run was needed. The [X post draft](drafts/x_post.md) is ready. The X URL is pending in `finetune.post`, and these draft updates still need publication approval.

**Dec 7 submission update.** The private gpt-oss draft selects `grpo-wc3-live-r1`. Its three-seed Hospital B utility is 0.1129 versus 0.0866 for the base veto. The public replay recipe uses the original SFT adapter and the exact three-policy GRPO groups. The publish checklist covers uploading the merged model and both training artifacts, then rerunning the judge command from a clean checkout. The manifest is still a private draft.

**Dec 8 preflight.** The judges' evaluation now reads the same Hospital B charts from a NumPy archive and requires neither pandas nor PyArrow. Its screener results match all three saved draws, and the seed-0 prompts match exactly. The writeup documents why we combined the clinical timing reward and White Circle policy scores before training. The release dataset is `lucy143/halo-sepsis-veto-training`; the earlier dataset repository must stay private because its old trajectory revision has scanner findings. The release archive has a clean TruffleHog scan and includes the Codex submission-editing turn.

**Dec 8 demo support.** Gemini is building the 4-tab Lovable app from [demo/HANDOFF.md](demo/HANDOFF.md). The app data comes from `demo/build_demo_data.py`, written to `../demo-data/` outside the repo. It recomputes all 9 judge_eval runs exactly and holds 370 Hospital B patient timelines. The live model is deployed as Modal app `halo-live-demo` (`demo/modal_live.py`). Its gateway checks a key before any GPU starts, and it stops itself at a $5 hard cap. Raising that cap is the user's call. Spend so far is about $0.51. On 35 golden cases, the live model made the same keep/veto call as the saved eval 31 times; the flips sat near p=0.5. `demo/prompt.ts` renders the model's input in TypeScript and matches the eval code on all 35 golden cases (`demo/golden_check.mjs`). `demo/edge-veto-proxy.ts` is the server-side proxy for the key; it is not deployed. `baseten/` is the alternative Baseten deployment with a spend guard. The showcase and app data are in the private repo `lucyellu/halo-lovable-showcase` (data in `public/data/`, brief and renderer in `demo-kit/`). The Sepsis Explorer desktop app is in the private repo `lucyellu/sepsis-explorer`. Both repos are git-managed in place under `L:/Projects/white-circle/`.

**Dec 9 writeup and track update.** The Space writeup (`space/index.html`) is rewritten around wc3: the alert burden per two ICU beds, the cost (80.4% to 79.4% alerted by onset + 3h), "two policies vetoed too many alarms; a third fixed it" (why false alarms cost something, wc-r1 let septic patients slip 75.6% vs 82.2%; White Circle flags 32% to 22%), and a Platforms used table. `partner_tracks` is now modal, white-circle, nebius and openrouter (Modal $100.06 Dec 1-9; White Circle 10,600 checks, $26.50; Nebius 110 calls, $0.026; OpenRouter 530 calls, $0.18). SIRS look-alike is 4.57 (-21.6%). X post variants (single, 3-post and 6-post threads) are in `drafts/x_post_variants.md`, checked by `drafts/x_len.py`. The Lovable plan changed: Lovable can't import an existing repo, so `../lovable-showcase/LOVABLE_PROMPT.md` builds the app in Lovable from prompts, with data, `prompt.ts` and the proxy pushed into the repo Lovable creates. None of this is uploaded to HF or pushed to the public fork yet; that waits for the user's go-ahead.

**Dec 9 reproduction bundle.** [The reproduction guide](reproduction/README.md) documents the pinned Halo images, public model and training revisions, dataset and cohort hashes, saved result sources and offline White Circle reward replay. The CPU screener reproduced the recorded scores for all three seeds. The launcher runs the full comparison on one H100 and writes fresh summaries and replies. The published Space and public fork still need the bundle updates after approval.

**Wording rule (user, Dec 9).** Don't lean on "nurse habits", the nurse narrative, or "quiet"/"safe" as descriptions. Say what was measured: recording frequency, alerts per two beds. Call wc-r1 "the earlier two-policy model that vetoed too many alarms", never "top-scoring", and say why false alarms cost something.

**Dec 9 Hugging Face rerun.** The public-checkout three-seed run on one H200 matched every saved screener metric and scored 0.0865 to 0.1142 for the base and trained veto. The writeup links the per-seed results.

**Dec 9 X drafts.** The active Sepsis Explorer X tab has a submission opener and two threads drawn from the TED Talk decks. Both threads are in `drafts/x_post_variants.md`. Review the two threads in Explorer before choosing what to post.

**Next (pick up Dec 9).**
1. Gemini: build the 4-tab app from `demo-kit/HANDOFF.md` in `lucyellu/halo-lovable-showcase`, with data from that repo's `public/data/`. Deploy `edge-veto-proxy.ts` and set the secrets `HALO_LIVE_URL` and `HALO_LIVE_API_KEY` by hand; the key file is in `assets/keys/`. The app should call `wake` on page load: a cold start takes about 3 minutes, and warm calls under 1 second.
2. Check the app shows the wc3 headline numbers from HANDOFF.md (FA/pt-day 4.70 to 3.60, utility 0.0866 to 0.1129, sensitivity 0.306 to 0.318), with the saved decision as the reference and live answers labeled "re-run live".
3. Live demo budget: $0.51 of the $5 cap is spent and the app is cold. Re-arming it (`modal run competition/demo/modal_live.py::reset_budget`) is the user's call.
4. Once the Lovable URL exists, add `lovable` to `partner_tracks`. Then do the final `final_review: true` push to the public fork per `drafts/PUBLISH_CHECKLIST.md`, before 2026-12-13 23:59 PT.
5. Before making either showcase repo public, remove the Windows home paths in `sepsis-explorer/scripts/` (build_submission_hub.py, extract_nvsr_state_sepsis.py).
6. After any rebuild of `demo-data/`, re-copy it into `halo-lovable-showcase/public/data/` and push.
Main entry is live and beating the clean 2019-winner screener on hospital B with massive nurse alert reductions and preserved general skills. Full tables: [results/SUMMARY.md](results/SUMMARY.md), sections N (shortcut check), O, P, Q, R.
- **Task 0 (shortcut check, committed `25ffa91f`):** `signature_entry.py` without `ICULOS`, `HospAdmTime`, all 28 `count8_*` columns, and all `NaN` missingness splits (`models/signature-clean`, 1.46 MB, 94 dense features) scores **0.1053** utility at B's mix (vs XGBoost 0.0753, 4.84 FA/pt-day, 5.43 alerts/nurse/shift). Dropping `count8_*` alone actually *helped* B transfer (0.117 → 0.130). Adopted `models/signature-clean` as the pinned screener.
- **Task 1 (full-scale veto data, committed `85bf10b4`):** `sepsis/veto_port_data.py` builds 53,091 train / 6,036 val hourly alarm rows from 5-fold A-train OOF alarms of `signature-clean` (every 3rd alarm hour across all 9,410 alarming patients, 7.04% true alarms, zero overlap with B's 47,979 alarm hours).
- **Critical root-cause discovery (attention sinks):** Running `eval/general_check.py` early caught that Halo 1.3.0's default `reset_sinks: true` on `gpt-oss-20b` neutralizes all 24 layers' attention sinks to `dtype.min`, collapsing general skills in vLLM (`0.895 → 0.065–0.100`, 0% math/tools) and degrading clinical discrimination. Switching SFT and GRPO to `halo:blackwell-1.3.0` (1× B200) with **`reset_sinks: false` + `attn_implementation: flash_attention_4`** keeps pretrained sinks live, restoring `general_check` to **0.830** (tools **1.00**, IFEval **0.96**, MMLU **0.70** vs base 0.62) and lifting veto utility strongly.
- **Tasks 2 & 3 (live-sinks SFT + GRPO, units + SIRS look-alike slice):**
  - Screener alone (`signature-clean`): B-mix **+0.1053**, sens 0.315, 4.84 FA/pt-day, 5.43 alerts/nurse/shift; base `gpt-oss-20b` veto matches it (+0.1052, 49 vetoes, 85.7% parse).
  - **`grpo-live-v6-r1`** (60/40 groups, Blackwell FA4): B-mix **+0.1163**, sens **0.3161** (higher than screener!), 4.54 FA/pt-day, 5.11 alerts/nurse/shift; beats screener in **all 6 simulated units** (typical B 83.5%, surgical 95.0%, flu 54.5%), general check **0.815**.
  - **`grpo-live-v6-r1b`** (50/50 groups, Blackwell FA4, natural greedy 0.50): B-mix **+0.1275** (+0.0222 over screener), sens 0.275, **1.92 FA/pt-day (−60.3%)**, **2.27 alerts/nurse/shift (−58.2%)**, **SIRS look-alike FA −57.5%** (2.47 vs 5.82 FA/pt-day), beats screener across all 5 normal units (typical B +0.1227 / 67.0% wins, surgical +0.1183 / 88.5% wins), 100% parse & numeric chart citations, general check **0.830**.
- **Task 4 (calibrated D alone):** Tuning `d/`'s `P(alarm)` on A-test (968 stays, `tau = 0.66`, $0.71 Modal) lifts B-mix from **−0.040 → +0.1898** (typical B +0.1914, 92% wins vs XGB, 2.11 FA/pt-day). Caveat: `d` had neutralized sinks and saw `up to hour {cut}` (78% alarm rate past 100h), though it still leads every tabular model on `<=48h` and `<=72h`; strict first-alarm sens is 0.158.
- **Task 5 (judges' eval command):** `sepsis/judge_eval.py` + pure-NumPy `lgbm_numpy.py` (bit-identical to LightGBM, zero extra installs) verified end-to-end on 1× H100 (seed 0, 3,000 fresh distinct B patients, exact `evaluate_sepsis_score()`): **12.2 min** runtime, `grpo-live-v6-r1` **+0.1138** vs base **+0.1028** (+0.0110, 97.6% veto precision, zero lost detections).
- **Modal spend (Dec 5 `halo-port-veto`):** **$32.23** total ($28.75 Task 2, $0.89 Task 4, $2.19 Task 5, $0.58 Task 6), inside the $40 Task 2 budget.
- **Blocked / next (needs credentials from user):**
  1. **White Circle GRPO rounds (`grpo-live-wc-r1/r2`):** Pipeline is wired (`whitecircle_policies.json`, `score_wc_groups.py` at ≤4.5 checks/s, 350 `sft-live` rollout candidates staged on `halo-runs`), blocked on a valid `WHITECIRCLE_API_KEY` (`assets/keys/whitecircle_api_1.txt` returns 401; `.env` is blank) + `environment_id` + region (`us`/`eu`).
  2. **3-seed `judge_eval.py` on final checkpoint** (`base` vs final WC-GRPO model, seeds 0/1/2, ~$4.80).
  3. **Task 7 (Dec 7 insurance submission):** Needs `HF_TOKEN` to upload final merged model + datasets to Hugging Face, plus explicit confirmation to push `submission.yaml` (`final_review: true`) + `SUBMISSION.md` to public fork `lucyellu/halo` and publish writeup/X post.

## Earlier handoff (Dec 5, 11:00 UTC)
Everything is now scored with the **official 2019 utility** (`sepsis/official.py`, Challenge scorer vendored unchanged). Full tables: [results/SUMMARY.md](results/SUMMARY.md), sections L, M, "Simulated units" and N.
- **L:** hourly XGBoost on A-train, values only, no ICULOS/HospAdmTime (`sepsis/models/xgb-hourly`): OOF utility 0.258, AUROC 0.726, threshold 0.44.
- **M, one B sample (1,142 septic + 2,000 controls), utility at B's real mix:** XGBoost **0.075**, base gpt-oss alone 0.038, D-trained alone −0.040, veto GRPO 0.071 (−27% false alarms), veto SFT 0.001 (vetoes everything: trained behind the old XGBoost). The sample's own official utility (36% septic) ranks by alarm rate and is misleading. Reference: 2019 winner 0.43 on seen hospitals, −0.12 on unseen C.
- **Simulated units** (`sepsis/units.py`; plan "Evaluation design"): typical B, older, younger, surgical-/medical-heavy, flu season; 200 paired draws of 500 patients. Age and unit type do not change B's septic rate (5.6–6.1%); only flu season does (10.8%). No system beats XGBoost in a typical unit. Base wins on medical-heavy units (67% of draws), D only in flu season. Veto GRPO ties XGBoost everywhere but flu season with 25% fewer alerts per nurse per shift (2.4 vs 3.2 at 1:2 nursing).
- **Rate line in the prompt** ("this unit's usual sepsis rate is about X%"): makes both models alarm less (helps utility), but base adjusts only 2.3 points of alarm share from 3% to 12%, and D not at all. Not a usable threshold knob.
- **Spend:** Modal about $22.7 total (M $4.9, rate test $2.0), of the $25.8 allowed.
- **N, port of the 2019 winner** (`sepsis/signature_entry.py`: signature features, LightGBM on each hour's utility gain, A-train only): utility at B's mix **0.155** (0.117 without ICULOS/HospAdmTime) vs XGBoost 0.075; beats XGBoost in every simulated unit (typical B 0.147, 80% of draws). It alarms more (4.9 false alarms per patient-day, 5.8 alerts per nurse per shift) but at the hours the metric pays for. **This is now the baseline to beat**, not XGBoost. Runs as `table:<name>=<csv>` in `official.py score` and `units.py score`.
- **Next options:** put the veto behind the port instead of XGBoost (its extra false alarms are what a veto could remove); veto GRPO is the only LLM setup that holds up across units; retrain it behind the new scorer, or make the sampler the judges' fresh-item generator (`units.sample_unit` on all of B draws distinct patients).

## Earlier handoff (Dec 5, 05:00 UTC)
Main model gpt-oss-20b. All F/H/I/J/K numbers are on hospital B with vLLM greedy; full tables in [results/SUMMARY.md](results/SUMMARY.md) (sections F, H, I, J, K).
- **Headline: no LLM setup beats XGBoost alone on B yet.** XGBoost (values only) scores v6 0.295 on B natural-large (2,000 charts, 114 septic).
- **F, XGBoost score in the prompt:** base 0.287, SFT 0.311 (not significant). The trained model's holds against XGBoost are mostly right; its extra alarms are mostly wrong.
- **H, veto design** (XGBoost decides, the LLM may only veto its alarms; `sepsis/veto.py`). At B's mix a veto pays only above about 95% precision, because v6 weighs one septic chart 16.5× a non-septic one. Every model so far vetoes at 79–92% precision, so every one loses v6. The base model under the veto prompt never vetoes.
- **I, veto training:**
  - SFT at the real mix (28% true alarms, lr 3e-5, 300 steps, validation loss still falling) learned the base rate. It vetoes 75% of B's alarms: v6 0.195.
  - GRPO with v6 on the veto task. Run 1 collapsed (unparseable output). With KL 0.05, floor −1 and lr 5e-6 it is stable, 237 steps. It recovers to **0.268 on B natural-large** (62 vetoes, 90% right) and **0.377 vs XGBoost's 0.363 on the SIRS mimic slice** (within noise).
- **J, hourly "snooze" replay** (1,142 septic + 2,000 non-septic B patients, 45,470 XGBoost alarm hours; 2019 timing, credit 12 h before to 3 h after onset). XGBoost alone: sensitivity 0.218 (43% of septic first alarm >12 h early), 3.2 false alarms per patient-day, 444 alerts per true case. Veto SFT: sensitivity 0.068. Veto GRPO: 0.201, false alarms −26%, alerts per true case 379 (−15%).
- **K, confidence-gated veto** (tau tuned on A for 95% veto precision: SFT 0.971, GRPO 0.679, applied unchanged to B). Snapshot B natural-large: SFT gated 0.2949, GRPO gated 0.2968 vs XGBoost 0.2947 (ties). Replay: SFT gated keeps sensitivity (0.217) with false alarms −10% and alerts per true case −8%.
- **Spend:** Modal about $15.8 total since Dec 1 (credits; $13.09 + about $2.7 for J/K), of the $25 cap. A GRPO run with eval costs about $2.2.
- **Lessons:** never wrap `modal run --detach` in `timeout`, because killing the client cancelled the app. Halo refuses a non-empty `output_dir`, so use a fresh `variant` name per GRPO run (`veto_grpo --variant ...`).
- **Next options:**
  1. A second GRPO epoch, or a higher-veto-cost reward that pushes precision past 95%.
  2. Let the LLM veto only above a confidence, or restrict vetoes to the SIRS slice, where it already ties or wins.
  3. Accept XGBoost + LLM reason (no veto) as the entry and spend the rest on the writeup.

### Morning of Dec 5
The repo is `halo-private`, branch `work`, pushed to the private `origin`. The overnight results come first (full tables in [results/SUMMARY.md](results/SUMMARY.md)); the Dec 4 and Dec 2 notes below still hold except where this says otherwise.
- **Track decision (your call, Dec 4):** Qwen3.6 is reference only (ft-hf). The main model is Nemotron 3.5 Lightning or gpt-oss-20b, decided by test D. Decisions use 300+ charts; the final eval 500+.
- **D, trainability test: both models train, gpt-oss-20b comes out slightly ahead.** The same LoRA SFT recipe ran on one Modal H100 each (Halo 1.3.0 loaded both at ep1): 200 steps on 2,844 A-train charts (50% septic), target `{"decision": "alarm"|"hold", "reason"}`. Scored with vLLM on 300 A-test and 300 B charts, balanced 150/150 (natural-mix rows are in SUMMARY; with 17–27 septic charts they are too noisy to decide on).

  | Model | A-test v6 base → trained | B v6 base → trained | Trained sens / FAR (A, B) | Tokens/answer trained | Step time |
  |---|---|---|---|---|---|
  | gpt-oss-20b | 0.13 → **0.27** | 0.15 → **0.24** | 0.57 / 0.21, 0.55 / 0.21 | 48 | 1.1 s |
  | Nemotron 3.5 Lightning | −0.05 → 0.18 | 0.07 → **0.24** | 0.77 / 0.50, 0.72 / 0.39 | 51 | 2.5 s |
  | XGBoost on values (Kaggle a), for scale | 0.39 | 0.28 | 0.71 / 0.20, 0.40 / 0.07 | – | – |

  - Both gain about 0.1–0.2 from 200 SFT steps. On B they tie; on A gpt-oss leads by 0.09 (about 1.5 standard errors) with far fewer false alarms. Base Nemotron alarms on almost everything (FAR 0.85 on A).
  - gpt-oss trains 2.2× faster per step. Recommendation: **gpt-oss-20b as the main model**, but the margin is thin; a second seed or a 500-chart eval would settle it.
  - Neither LLM reaches the tabular XGBoost yet. 92% of the values the trained reasons cite equal the chart's latest value.
  - gpt-oss ran with the no-reasoning template (empty analysis channel) for base and trained alike, from the BF16 mirror.
- **Kaggle b, shortcut probe:** XGBoost on measurement counts only (no values) reaches AUC 0.77 inside hospital A but 0.64 at B (v6 0.31 / 0.12 balanced). Charting frequency predicts sepsis within a hospital and doesn't transfer, so hospital B is the honest test set.
- **Kaggle c, general-skills check:** not run. The T4 kernel (gpt-oss only) sat in Kaggle's GPU queue all night; Nemotron's 63 GB can't fit on Kaggle's 2 × 16 GB anyway. Run it on Modal with the vLLM image instead (about $0.30 per model).
- **Spend overnight:** Modal $4.40 for D (credits; workspace total now $5.07), Kaggle $0. Under the $15 cap.
- **What failed:** (1) the first two Modal launches never started a GPU stage: the vLLM image lacked `python` and Modal's client libraries (fixed in `modal_trainability.py`); (2) both Nemotron evals hit `max_num_seqs (1024) exceeds available Mamba cache blocks (699)`. `eval_vllm.py` now caps it at 256, and both were rerun.
- **New code:** `competition/sepsis/stage_2019.py` (A/B splits and charts), `board.py` (metrics), `eval_vllm.py`, `competition/modal_trainability.py`, `competition/kaggle/`. `reward.parse` also reads the plain `decision` format (23 tests pass).
- Next: confirm the main model, then GRPO with reward v6 on it, starting from the SFT adapter, on Modal.

### Dec 4

- **Deadline:** the plan says Dec 13, 11:59 PM PT, but the `competition` branch README and AGENTS.md still say Dec 10, 11:59 PM CET. Plan for Dec 10 until the organisers confirm.
- **2019 data columns:** no GCS, PaO2, vasopressors, urine output, antibiotics or cultures; for breathing only SaO2, FiO2 and PaCO2. So no full SOFA and no qSOFA (no GCS).
  - Hospital A: 20,336 patients, 1,790 septic (8.8%). Hospital B: 20,000 patients, 1,142 septic (5.7%). No patient is in both.
  - `competition/sepsis/data/ch2019-patients.csv` gives each patient's hospital.
- **Reward v6** (`competition/sepsis/reward.py`) replaces the v4/v5 points; it is class-balanced:
  - score = 0.5 × mean over septic charts + 0.5 × mean over non-septic charts, whatever the mix (`balanced_score`)
  - septic: alarm 12–6 h before onset rises 0 → +1, 6–0 h +1, up to 3 h after shrinks to 0; missed (from 6 h before) or later −1.5. An alarm more than 12 h early counts as a non-septic chart.
  - non-septic or mimic: hold +1, false alarm −1. Unreadable −1.5.
  - training: `points_score` multiplies each example by 0.5 / (its class's share in the batch). With `scale_rewards: group` that weight is constant within a group, so it mostly rescales the points term against the Brier term rather than changing the ranking.
  - on dev73 at 7% / 25% / 50% septic: always alarm 0.000 at each mix, never alarm −0.250 at each mix, SIRS ≥ 2 +0.151 / +0.209 / +0.171. Tests: `competition/sepsis/test_reward.py` (22 pass).
- **Zero-shot screen** (`competition/sepsis/screen.py`; logs in `competition/sepsis/runs/screen-n100`): 100 dev73 charts per model (50 septic, seed 0), k = 0 prompt, thinking off where the model allows. Total cost $0.19.

  | Model | Score v6 | Sensitivity | False alarms | AUC P(inf) | Tokens/answer | Cost |
  |---|---|---|---|---|---|---|
  | Gemma 4 26B-A4B | 0.24 | 0.60 | 0.26 | 0.70 | 247 | $0.024 |
  | gpt-oss-20b (reasoning can't be turned off) | 0.23 | 0.64 | 0.32 | 0.71 | 1,176 | $0.022 |
  | Qwen3.6-35B-A3B (planned main model) | 0.22 | 0.52 | 0.18 | 0.72 | 300 | $0.049 |
  | Ministral 3 8B | 0.19 | 0.78 | 0.54 | 0.63 | 450 | $0.036 |
  | Qwen3-14B (stand-in: no provider serves Qwen3-8B) | 0.10 | 0.50 | 0.28 | 0.65 | 207 | $0.038 |
  | Nemotron 3.5 Lightning (Nebius, thinking off) | 0.09 | 0.64 | 0.46 | 0.58 | 275 | $0.020 |
  | SIRS ≥ 2 rule, same charts | 0.23 | 0.54 | 0.20 | – | – | – |

  Every model reads at least 99% of answers. No model beats the SIRS rule zero-shot by more than noise (±0.07 at n = 100), so training has to add the gain.
- **General-skills check** (`eval/general_check.py`): 200 seeded items (arithmetic and word problems, IFEval-style rules, MMLU sample, function calls), against any OpenAI-compatible endpoint (`--base-url` or `VLLM_SERVER_URL`). A 20-item test on Ministral 3 8B scored 18/20.
- **Halo on Modal works** (`competition/modal_smoke.py`, one H100, image `halo:hopper-1.3.0` with `whitehalo==1.3.0`):
  - `whitehalo doctor` passes all checks inside the container.
  - The Qwen3-4B UltraChat LoRA example ran 10 steps: loss 1.67 → 1.21, eval loss 1.13, train_runtime 103 s. That's about 10 s per step at 16 packed rows of up to 4K tokens, with no errors.
  - Wall time 3.5 min for the successful run (200 s inside the container). Modal billed $0.58 for both attempts together, all paid from credits.
  - The first attempt died after 2 min on a dropped connection from the Hugging Face Hub (unauthenticated). The script now downloads the model first, with retries. A `huggingface-secret` Modal secret (HF_TOKEN) would avoid the rate limits; none exists yet.
  - Spend cap: the function's 40-minute timeout (about $2.60 of H100) is the hard stop. Modal's CLI can't set a workspace budget; set one in the Modal dashboard (Settings → Usage).
- Next (as of Dec 4, superseded by the Dec 5 notes): base Qwen3-4B and Qwen3.6-35B-A3B on the dev streams, then a 4B GRPO smoke run.

### Dec 2 handoff
- Done:
  - The ft-hf track is acknowledged in `competition/SUBMISSION.md`. `submission.yaml` still names Qwen3-4B-Instruct-2507.
  - A `source: python` reward term was added in `halo/rewards/graders/verifiable.py`, with tests and docs.
  - `competition/sepsis/reward.py` is the qualia **v4** reward:
    - points table v3, broken JSON scored -2 / -3
    - weights 3.0 (points) and 2.0 (Brier)
    - checked against `grpo_sepsis.py`: identical up to a constant (+3.5)
  - `competition/sepsis/build_dataset.py` builds **case streams**: 0, 2, 4, 6 or 8 earlier patients with outcomes, then the chart to call.
    - train: `data/sepsis/streams-train.jsonl` has 1,560 rows, 50% septic
    - eval: every dev chart at every k, with examples nested (k=4 is the k=2 examples plus 2 more), never the chart's own patient or its matched pair
    - prompts: 17.4K tokens at most, about 12K median at k=8
  - `competition/sepsis/evaluate.py` reports AUC, points, actions and collapse per k.
    - each seed draws different example patients
    - uses vLLM if installed, Transformers otherwise
    - only tested with fake answers
  - `online-grpo-qwen3-4b-sepsis.yaml` is updated for streams: beta 0.04, max_prompt_length 18432.
  - Rebuild the data:
    - `python competition/sepsis/build_dataset.py train competition/sepsis/data/train.jsonl data/sepsis/streams-train.jsonl`
    - copy `competition/sepsis/data/dev73.jsonl` to `data/sepsis/dev73.jsonl`
    - (source copies of the qualia data, from `ai-research/hindsight/qualia/sepsis-grpo/data`, are in the repo so cloud sessions can rebuild)
- Data gathered (Dec 3), see the "Data in the repo" section of [WORKFLOW.md](WORKFLOW.md):
  - `competition/sepsis/fetch_data.py` fetches everything into `data/raw/` (git-ignored), with retries for PhysioNet's 502s. It uses certifi because Python's certificate store on the PC is stale.
  - On the PC now: `data/raw/challenge-2012` (12,000 stays, sets a/b/c with outcomes), `eicu-demo` (31 tables, including `note`, `microLab`, `infusiondrug`), `mimic-iv-demo` (local only), `pmc-patients` (V2 JSON).
  - Committed: `competition/sepsis/data/ch2019-set{A,B}.parquet`, all 40,336 patients of the 2019 challenge (7 + 6 MB; the earlier 17 MB single file was over the 10 MB limit and was replaced on Dec 4).
  - `data/guidelines/` (Firecrawl, not committed): Surviving Sepsis 2021, Sepsis-3, the 2019 challenge paper.
  - The 2019 organisers' infection window, from their paper: antibiotics first, then cultures within 24 h; cultures first, then antibiotics within 72 h; antibiotics given for at least 72 consecutive hours. Onset is the earlier of suspicion and the SOFA rise (2 or more), provided the SOFA rise falls between 24 h before and 12 h after suspicion. Reuse this for eICU.
  - Not fetched: Synthea (optional in the plan).
- Qualia result (Dec 1): the v3 run (Qwen3-8B, points v2, beta 0) collapsed to "always recheck", AUC 0.51 at checkpoint-125. The v4 fixes are in our port.
- Model decision: **Qwen3.6-35B-A3B** for the main run (online GRPO recipe at EP2: 1 vLLM GPU plus 2 trainer GPUs), Qwen3-4B for cheap debugging.
  - The 1M-context models (Inkling, Nemotron Super) can't do online GRPO in Halo, and we only need about 18K tokens anyway.
  - `submission.yaml` `extra.model` still needs changing once 35B is confirmed working.
- Next, in order:
  1. **Claim GPU credits (Modal and Baseten) by Dec 4.** You need to add a card and install the `halo-competition` GitHub App on both repos.
  2. Run the CPU tests and ruff in the Halo Docker image; they haven't run yet. Check that Halo parses the recipe.
  3. **Base Qwen3-4B on the dev streams** (`evaluate.py`, 3 seeds). Do examples help with no training? This is the cheapest test of the whole idea.
  4. 4B GRPO smoke run (5–10 steps): rewards vary within groups (reward_std > 0), parse rate is high, no collapse.
  5. Port the recipe to Qwen3.6-35B-A3B, starting from `examples/grpo/online/qwen3_5/online-grpo-qwen3.6-35b-a3b-smoke.yaml`. Thinking is on by default, so turn it off.
  6. Main run, then eval the checkpoints at k=0..8, 3 seeds, base vs. trained.
  7. Stretch: test-time LoRA updates as outcomes come in (the "updates model weights" part).
  8. Fill in `submission.yaml`: eval_command must fit the 30-minute rerun, plus the HF checkpoint and dataset. Write `SUBMISSION.md` and the writeup.
- Caveats to remember:
  - AUC on 292 charts moves by about ±0.07 from noise. Compare k values only across all 3 seeds.
  - Examples with outcomes reveal that the target is sepsis; only the k=0 prompts are blinded.
  - Train charts don't record which hospital (set A or B) they came from, so streams aren't per-hospital.
- Open questions:
  - Is vLLM available in the judges' rerun? Ask in Discord.
  - The same-patient reading of "examples" (one patient's chart growing over time) was set aside. Streams currently use *other* patients.

## Unknowns
- How compute credits are claimed: via the Discord invite after acceptance.
- Per-track rules: the terms say they're "on the track page", but none were found.
- Contact: halo@whitecircle.ai
