# Private Pre-Publish Checklist (DO NOT PUBLISH until Dec 7 / user sign-off)

All competition deliverables are drafted privately inside `halo-private` (`final_review: false`). Nothing has been pushed to `public` (`lucyellu/halo`), uploaded publicly to Hugging Face, or posted on X.

## Drafts ready right now (private)

| Requirement | Private draft location | Status |
|---|---|---|
| Submission metadata | `competition/submission.yaml` | Schema validated against `halo/competition`, `final_review: false` |
| ≤1-page summary | `competition/SUBMISSION.md` | Draft complete, rules acknowledgment signed |
| Public writeup (HF Space) | `competition/space/README.md` + `competition/space/index.html` | Draft complete with `PRIVATE DRAFT` banner |
| X post (required for `ft-*`) | `competition/drafts/x_post.md` | Draft complete (`[WRITEUP_URL]` placeholder) |
| Model card (`lucy143/gpt-oss-20b-sepsis-veto`) | `competition/drafts/MODEL_CARD.md` | Draft complete |
| Dataset card (`lucy143/halo-sepsis-veto-data`) | `competition/drafts/DATASET_CARD.md` | Draft complete |
| Reproducible judges' eval | `competition/sepsis/judge_eval.py` + `lgbm_numpy.py` | Verified on 1× H100 (~12 min) |

## Remaining steps before publishing (Dec 7 insurance / Dec 10 cutoff)

1. **Score Round 2 (`grpo-wc-live-r2`)** once `ap-l2xiMd2hYW5gRlCp3xaqZ1` completes and compare against `grpo-wc-live-r1` (`+0.1348` B-mix, `0.825` general).
2. **Run 3-seed `judge_eval.py`** (`seeds 0, 1, 2`) on `base` vs the winning checkpoint (~$4.80 Modal H100) and update `result.baseline`, `result.value`, `result.repeats: 3`, and tables in all drafts.
3. **Optional private staging on Hugging Face** (account `lucy143`):
   - Upload merged winning model → `lucy143/gpt-oss-20b-sepsis-veto` (**private** initially) with `MODEL_CARD.md` as `README.md`.
   - Upload training JSONLs (`sft-train.jsonl`, `sft-train-bal.jsonl`, `sft-val.jsonl`, `grpo-prompts.jsonl`) → `lucy143/halo-sepsis-veto-data` (**private** initially) with `DATASET_CARD.md` as `README.md`.
   - Upload `competition/space/` → HF Space `lucy143/halo-sepsis-veto` (**private** initially).
4. **Optional (only if entering agent-trajectories bonus):** scrub secrets with `trufflehog`, compress session logs to `trajectories.tar.gz`, upload to HF and list in `trajectories:`.
5. **When user says "Publish" (Dec 7 or final):**
   - Remove the `PRIVATE DRAFT` banner from `competition/space/index.html` and fill final URLs in `MODEL_CARD.md`, `x_post.md`, `SUBMISSION.md`, and `submission.yaml`.
   - Flip HF model, dataset, and Space from **private → public**.
   - User posts `competition/drafts/x_post.md` on X (tagging `@whitecircle_ai` / `#HaloCompetition` with live Space URL) and gives us the post URL.
   - Put the live X URL in `finetune.post`, live Space URL in `writeup`, live HF URLs in `finetune.checkpoint` and `finetune.dataset`, and set **`final_review: true`** in `competition/submission.yaml`.
   - Verify no file > 10 MB and zero secrets in tracked files, verify `halo-competition` GitHub App is installed on `lucyellu/halo`, and push to `public work`.
