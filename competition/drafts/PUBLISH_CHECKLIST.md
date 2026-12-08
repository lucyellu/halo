# Private Pre-Publish Checklist (Target: Dec 11 — Cutoff: Dec 13, 11:59 PM PT)

All competition deliverables are drafted privately inside `halo-private` (`final_review: false`). Nothing has been pushed to `public` (`lucyellu/halo`), flipped public on Hugging Face, or posted on X.

## Drafts ready right now (private)

| Requirement | Private draft location | Status |
|---|---|---|
| Submission metadata | `competition/submission.yaml` | Schema validated against `halo/competition`, `final_review: false` |
| ≤1-page summary | `competition/SUBMISSION.md` | Draft complete, rules acknowledgment signed |
| Public writeup (HF Space) | `competition/space/README.md` + `competition/space/index.html` | Draft complete with `PRIVATE DRAFT` banner |
| X post (required for `ft-*`) | `competition/drafts/x_post.md` | Draft complete (`[WRITEUP_URL]` placeholder) |
| Model card (`lucy143/gpt-oss-20b-sepsis-veto`) | `competition/drafts/MODEL_CARD.md` | Draft complete |
| Dataset card (`lucy143/halo-sepsis-veto-training`) | `competition/drafts/DATASET_CARD.md` | Draft complete |
| Reproducible judges' eval | `competition/sepsis/judge_eval.py` + `lgbm_numpy.py` | All three saved screener results matched. The stock-image seed-0 pair scored `0.1028 → 0.1201` in 22.6 minutes with cached weights. |

## Pre-staged right now (all PRIVATE — nothing published yet)

1. **HF Space:** `https://huggingface.co/spaces/lucy143/halo-sepsis-veto` — **PRIVATE STAGED** (`README.md` + `index.html`).
2. **HF Dataset:** `https://huggingface.co/datasets/lucy143/halo-sepsis-veto-training` is the private release dataset. It contains Hospital A files, `wc3-scored-groups.jsonl`, `sft-adapter/`, and the scrubbed trajectory archive. Keep the old `lucy143/halo-sepsis-veto-data` repository private. Its history contains an archive revision flagged by TruffleHog, even if a new archive is uploaded over it.
3. **HF Model:** `https://huggingface.co/lucy143/gpt-oss-20b-sepsis-veto` — **PRIVATE STAGED** (`README.md`, config, tokenizer, `training_provenance.json`).
   - The staged metadata and model card point to the three-policy checkpoint. The private model repository hit a storage cap on the earlier dry run, so the full-weight upload is pending.
4. **3-seed `judge_eval.py` (both checkpoints verified):**
   - Primary (`grpo-wc3-live-r1`): `0.0866 → 0.1129` against base across three seeds, with 22% fewer estimated alerts per nurse per shift.
   - Stock-image seed-0 preflight: `0.1028 → 0.1201` with no token or extra packages. The earlier trained seed-0 result was `0.1215`. See `competition/results/judge-eval/stock-seed0.json`.
   - Two-policy comparison (`grpo-wc-live-r1`): `0.1160` mean utility and 51% fewer estimated alerts, with fewer septic patients alerted by onset plus three hours.
5. **Held-out Hospital B White Circle audits:** **DONE** (`600/600` 2-policy `17.0% → 14.0%`, `400/400` 3-policy `32.0% → 22.0%`, 0% contradictions).
6. **Track 2 (`ft-nemotron` on `work-nemotron`):** The trained checkpoint cut false alarms and lowered mean official utility from `0.0857` to `0.0743` across three held-out draws. The branch is a private experiment.

## Publish-day steps (Dec 11 — ahead of Dec 13, 11:59 PM PT cutoff; ONLY when user says "Publish")

1. **Verify the private archive, then flip HF repos public & upload full 42 GB merged weights:**
   - Confirm the hosted archive matches the SHA-256 in `staging/trajectories_audit.json` before changing dataset visibility.
   - Flip `lucy143/gpt-oss-20b-sepsis-veto`, `lucy143/halo-sepsis-veto-training`, and `lucy143/halo-sepsis-veto` from **private → public**.
   - Run `python -m modal run competition/modal_port_veto.py::stage_hf_private --model-dir /mnt/halo/port-veto/gpt-oss-20b/merged-grpo-wc3-live-r1 --public --full-weights` to upload the merged BF16 checkpoint, scored groups, starting SFT adapter, and cards.
   - Run the manifest evaluation from a clean checkout in `halo:vllm-0.32.0-1.3.0` using anonymous access to the public weights. Confirm the three-policy seed-0 result before marking the submission final.
2. **Finalize writeup & post on X:**
   - Remove the `PRIVATE DRAFT` banner from `competition/space/index.html` and re-upload to `lucy143/halo-sepsis-veto`.
   - User posts `competition/drafts/x_post.md` on X (with live Space URL `https://huggingface.co/spaces/lucy143/halo-sepsis-veto`, tagging `@whitecircle_ai` / `#HaloCompetition`) and provides the live X post URL.
3. **Lock `competition/submission.yaml` and push to public fork (`lucyellu/halo`):**
   - Fill `finetune.checkpoint`, `finetune.dataset`, `finetune.post`, `writeup`, and set **`final_review: true`**.
   - Verify `halo-competition` GitHub App is installed on `lucyellu/halo`.
   - Push to `public work` (`git push public work`). Do NOT push again after the cutoff.
