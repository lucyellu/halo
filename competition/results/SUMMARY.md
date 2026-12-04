# Overnight results, Dec 4–5: trainability test (D) and Kaggle baselines

All charts come from the PhysioNet/CinC 2019 challenge (open, CC BY 4.0), built by `competition/sepsis/stage_2019.py`, seed 0.
Hospital A is split by patient into A-train (80%) and A-test (20%); hospital B is held out whole. Each test set has 300 charts at
the hospital's natural septic share (A 27 septic, B 17) and a 150/150 balanced set that shares its 150 non-septic charts with the natural set.
One chart per patient: the 24 h up to a cut 0–12 h before Sepsis-3 onset (septic) or at a cut drawn from the septic cuts (non-septic).
Every score is reward v6 (class-balanced, so "always alarm" = 0, "never alarm" = −0.25). At n = 300 a score's standard error is roughly ±0.06;
the natural sets hold so few septic charts (17–27) that their sensitivity is very noisy.

## D. Trainability: same LoRA SFT recipe, one Modal H100 per model

Recipe (`competition/modal_trainability.py`): Halo 1.3.0 (`halo:hopper-1.3.0`), LoRA r 32 / alpha 64 on the non-expert projections
(attention q/k/v/o; Nemotron also its Mamba in_proj/out_proj; experts and router frozen, `moe_balancing: none`), 200 steps, 4 packed rows of 4,096
tokens per step, lr 1e-4 cosine, on 2,844 A-train charts (50% septic). Target: `{"decision": "alarm"|"hold", "reason": ...}`, the reason citing the
chart's latest values. Scored greedy with vLLM 0.32.0 (`halo:vllm-0.32.0-1.3.0`) after a streaming merge. Both models loaded and trained in Halo 1.3.0
on a single H100 (ep1, no EP). gpt-oss ran from the BF16 mirror `unsloth/gpt-oss-20b-BF16` with the no-reasoning multiturn template
(empty analysis channel) for base and trained alike.

| Model | Set | Base v6 | Trained v6 | Base sens / FAR | Trained sens / FAR | Tokens/answer (base → trained) |
|---|---|---|---|---|---|---|
| gpt-oss-20b | A-test balanced | 0.128 | **0.272** | 0.50 / 0.33 | 0.57 / 0.21 | 71 → 48 |
| gpt-oss-20b | A-test natural | 0.093 | 0.246 | 0.41 / 0.33 | 0.59 / 0.22 | 69 → 47 |
| gpt-oss-20b | B balanced | 0.145 | **0.235** | 0.46 / 0.27 | 0.55 / 0.21 | 67 → 47 |
| gpt-oss-20b | B natural | 0.006 | −0.036 | 0.41 / 0.24 | 0.35 / 0.21 | 64 → 47 |
| Nemotron 3.5 Lightning | A-test balanced | −0.046 | **0.182** | 0.94 / 0.85 | 0.77 / 0.50 | 120 → 51 |
| Nemotron 3.5 Lightning | A-test natural | −0.027 | 0.123 | 0.93 / 0.83 | 0.63 / 0.48 | 119 → 51 |
| Nemotron 3.5 Lightning | B balanced | 0.072 | **0.236** | 0.89 / 0.68 | 0.72 / 0.39 | 115 → 51 |
| Nemotron 3.5 Lightning | B natural | 0.059 | 0.170 | 0.82 / 0.67 | 0.65 / 0.37 | 109 → 50 |

| Model | Step time | Train loss (first → last log) | Train runtime | Parse rate base → trained | Cited values equal to the chart's latest |
|---|---|---|---|---|---|
| gpt-oss-20b | 1.13 s (about 14.5K tok/s) | 6.65 → 0.08 | 226 s | 1.00 → 1.00 | 91.7% |
| Nemotron 3.5 Lightning | 2.52 s (about 6.5K tok/s) | 3.05 → 0.15 | 503 s | 0.97 → 1.00 | 91.7% |

Cost: Modal billed $4.40 for D in total (from $0.67 to $5.07 on the workspace's ephemeral apps, all credits), including the first launch that
failed at startup and the Nemotron eval reruns. The pipeline's own estimate was $2.10 for the main run; the gap is container start-up and image pulls.

Failures, all recovered: (1) the vLLM image had no `python` and no Modal client dependencies, so the first two launches never started a GPU stage
(fixed in the image definition); (2) both Nemotron evals failed in vLLM: `max_num_seqs (1024) exceeds available Mamba cache blocks (699)` on one H100.
`eval_vllm.py` now caps `max_num_seqs` at 256 and both evals were rerun with `modal run competition/modal_trainability.py::evaluate`.

Files: `d-trainability/<model>/` holds `sft.yaml`, `train.log`, `merge.log`, `report.json`, and `eval-{base,trained}/` with `metrics.json` and
`out.jsonl` (one reply per chart, no chart text). `results-run1.json` is the pipeline's report (its Nemotron eval stages are the failed first tries).
`reason_fidelity.json` checks every value a trained reason cites against the chart.

## Kaggle a. XGBoost on A-train (CPU kernel `lucyellu/sepsis-2019-xgb-baselines`)

Trained on all 16,269 A-train charts, one per patient (1,422 septic, 8.7%). Features: last/min/max/mean of each variable over 24 h,
measurement counts over 6/12/24 h, age, sex, ICU hour. Alarm threshold chosen on out-of-fold A-train v6 (out-of-fold AUC 0.844).

| Set | v6 | Sensitivity | FAR | AUC |
|---|---|---|---|---|
| A-test natural | 0.365 | 0.70 | 0.19 | 0.85 |
| A-test balanced | 0.390 | 0.71 | 0.20 | 0.86 |
| B natural | 0.461 | 0.59 | 0.06 | 0.80 |
| B balanced | 0.282 | 0.40 | 0.07 | 0.75 |

## Kaggle b. Shortcut probe: measurement counts only

Same split and model, features only how often each variable was measured in the last 6/12/24 h, no values, no age, sex or hour.

| Set | v6 | Sensitivity | FAR | AUC |
|---|---|---|---|---|
| A-test natural | 0.282 | 0.63 | 0.23 | 0.73 |
| A-test balanced | 0.313 | 0.62 | 0.23 | 0.77 |
| B natural | 0.083 | 0.24 | 0.05 | 0.65 |
| B balanced | 0.123 | 0.20 | 0.04 | 0.64 |

Inside hospital A, which tests were ordered predicts sepsis almost as well as the values (AUC 0.77 vs 0.86); at hospital B the shortcut mostly
fails (0.64). The top features are 24 h counts of RR, HR, SpO2 and FiO2: charting frequency, which also partly encodes how much of the 24 h window
exists. A model trained on A can learn this, so B is the honest test.

## Kaggle c. General-skills check on Kaggle GPUs

Not run. Kernel `lucyellu/halo-general-check-vllm` (gpt-oss-20b, vLLM on T4 × 2) stayed QUEUED for Kaggle GPU all night. Nemotron 3.5 Lightning
cannot run there at all: 63 GB of bf16 weights against Kaggle's 2 × 16 GB. gpt-oss on T4 is also doubtful (Turing, no bf16).
