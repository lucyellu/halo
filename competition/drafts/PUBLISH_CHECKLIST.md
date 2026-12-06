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

## Pre-staged right now (all PRIVATE — nothing published yet)

1. **HF Space:** `https://huggingface.co/spaces/lucy143/halo-sepsis-veto` — **PRIVATE STAGED** (`README.md` + `index.html`).
2. **HF Dataset:** `https://huggingface.co/datasets/lucy143/halo-sepsis-veto-data` — **PRIVATE STAGED** (`sft-train.jsonl`, `sft-train-bal.jsonl`, `sft-val.jsonl`, `grpo-prompts.jsonl`, `README.md` — Hospital A only).
3. **HF Model:** `https://huggingface.co/lucy143/gpt-oss-20b-sepsis-veto` — **PRIVATE STAGED** (`README.md`, config, tokenizer, `training_provenance.json`).
   - *Dry-run catch:* HF Free tier has a private storage cap that rejects uploading the 42 GB BF16 safetensors while the repo is private. On publish day, flip `lucy143/gpt-oss-20b-sepsis-veto` **public FIRST**, then run `python -m modal run competition/modal_port_veto.py::stage_hf_private --public --full-weights` (~2 min over Modal's gigabit pipe, zero cap!).
4. **3-seed `judge_eval.py`:** **DONE** (`base` `+0.0866 ± 0.0262` → `grpo-wc-live-r1` **`+0.1160 ± 0.0015`**, +33.9%, won 3/3 seeds, 11.6 min/seed).
5. **Held-out Hospital B White Circle audit:** **DONE** (`600/600` scored, 0 errors, policy flags `17.0% → 14.0%`, 0% contradictions).

## Publish-day steps (Dec 7 or when user says "Publish")

1. **Flip HF repos public & upload full 42 GB merged weights:**
   - Flip `lucy143/gpt-oss-20b-sepsis-veto`, `lucy143/halo-sepsis-veto-data`, and `lucy143/halo-sepsis-veto` from **private → public**.
   - Run `python -m modal run competition/modal_port_veto.py::stage_hf_private --public --full-weights` so all 9 BF16 safetensors shards upload to the public model repo (~2 min).
2. **Finalize writeup & post on X:**
   - Remove the `PRIVATE DRAFT` banner from `competition/space/index.html` and re-upload to `lucy143/halo-sepsis-veto`.
   - User posts `competition/drafts/x_post.md` on X (with live Space URL `https://huggingface.co/spaces/lucy143/halo-sepsis-veto`, tagging `@whitecircle_ai` / `#HaloCompetition`) and provides the live X post URL.
3. **Lock `competition/submission.yaml` and push to public fork (`lucyellu/halo`):**
   - Fill `finetune.checkpoint`, `finetune.dataset`, `finetune.post`, `writeup`, and set **`final_review: true`**.
   - Verify `halo-competition` GitHub App is installed on `lucyellu/halo`.
   - Push to `public work` (`git push public work`). Do NOT push again after the cutoff.
