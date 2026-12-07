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
| Dataset card (`lucy143/halo-sepsis-veto-data`) | `competition/drafts/DATASET_CARD.md` | Draft complete |
| Reproducible judges' eval | `competition/sepsis/judge_eval.py` + `lgbm_numpy.py` | Verified on 1× H100 (~12 min) |

## Pre-staged right now (all PRIVATE — nothing published yet)

1. **HF Space:** `https://huggingface.co/spaces/lucy143/halo-sepsis-veto` — **PRIVATE STAGED** (`README.md` + `index.html`).
2. **HF Dataset:** `https://huggingface.co/datasets/lucy143/halo-sepsis-veto-data` — **PRIVATE STAGED** (original Hospital A files and trajectory archive). The three-policy upload adds `wc3-scored-groups.jsonl`, `sft-adapter/`, and the updated dataset card.
3. **HF Model:** `https://huggingface.co/lucy143/gpt-oss-20b-sepsis-veto` — **PRIVATE STAGED** (`README.md`, config, tokenizer, `training_provenance.json`).
   - The staged metadata predates the checkpoint switch. The full-weights upload uses the three-policy checkpoint and updated model card. The private model repository hit a storage cap on the earlier dry run.
4. **3-seed `judge_eval.py` (both checkpoints verified):**
   - Primary (`grpo-wc3-live-r1`): `0.0866 → 0.1129` against base across three seeds, with 22% fewer estimated alerts per nurse per shift.
   - Two-policy comparison (`grpo-wc-live-r1`): `0.1160` mean utility and 51% fewer estimated alerts, with fewer septic patients alerted by onset plus three hours.
5. **Held-out Hospital B White Circle audits:** **DONE** (`600/600` 2-policy `17.0% → 14.0%`, `400/400` 3-policy `32.0% → 22.0%`, 0% contradictions).
6. **Track 2 (`ft-nemotron` on `work-nemotron`) & Lovable Showcase (`lovable-showcase/`):** Staged privately (`final_review: false`, unpublished).

## Publish-day steps (Dec 11 — ahead of Dec 13, 11:59 PM PT cutoff; ONLY when user says "Publish")

1. **Flip HF repos public & upload full 42 GB merged weights:**
   - Flip `lucy143/gpt-oss-20b-sepsis-veto`, `lucy143/halo-sepsis-veto-data`, and `lucy143/halo-sepsis-veto` from **private → public**.
   - Run `python -m modal run competition/modal_port_veto.py::stage_hf_private --model-dir /mnt/halo/port-veto/gpt-oss-20b/merged-grpo-wc3-live-r1 --public --full-weights` to upload the merged BF16 checkpoint, scored groups, starting SFT adapter, and cards.
   - Run the manifest evaluation from a clean checkout using anonymous access to the public weights. Confirm the three-policy seed-0 result before marking the submission final.
2. **Finalize writeup & post on X:**
   - Remove the `PRIVATE DRAFT` banner from `competition/space/index.html` and re-upload to `lucy143/halo-sepsis-veto`.
   - User posts `competition/drafts/x_post.md` on X (with live Space URL `https://huggingface.co/spaces/lucy143/halo-sepsis-veto`, tagging `@whitecircle_ai` / `#HaloCompetition`) and provides the live X post URL.
3. **Lock `competition/submission.yaml` and push to public fork (`lucyellu/halo`):**
   - Fill `finetune.checkpoint`, `finetune.dataset`, `finetune.post`, `writeup`, and set **`final_review: true`**.
   - Verify `halo-competition` GitHub App is installed on `lucyellu/halo`.
   - Push to `public work` (`git push public work`). Do NOT push again after the cutoff.
