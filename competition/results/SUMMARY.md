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

# Dec 4–5: XGBoost score in the prompt (F), the veto design (H), veto training (I)

All on hospital B, gpt-oss-20b, vLLM greedy. B natural-large is 2,000 charts at B's own mix (114 septic); the SIRS slice is the 436 of them that
meet SIRS ≥ 2 on their latest values (55 septic), where the non-septic charts are the sepsis mimics. XGBoost is the values-only model of
`sepsis/xgb_values.py` (threshold 0.36, out-of-fold on A-train).

## F. XGBoost risk score in the prompt (`f-fold/`)

| B natural-large | v6 | Sensitivity | FAR | Overrides to hold (right) | Overrides to alarm (right) |
|---|---|---|---|---|---|
| XGBoost alone | 0.295 | 0.41 | 0.068 | – | – |
| base gpt-oss + score | 0.287 | 0.42 | 0.077 | 12 (11) | 31 (2) |
| SFT 200 steps + score | 0.311 | 0.53 | 0.141 | 26 (23) | 177 (16) |

The trained model's train loss fell from 6.96 to 0.09 (likely overfit). Its holds against XGBoost are mostly right, its extra alarms mostly wrong.

## H. Veto design: XGBoost decides, the LLM may only veto its alarms (`h-veto/`)

The final alarm = XGBoost alarm and not a readable "hold". `sepsis/veto.py` scores it. Two prompts:
- `offline.json`: F's decision prompt (score line shown, either decision allowed), read off F's evals. No new GPU.
- `veto-prompt.json`: the veto prompt of `sepsis/veto_data.py` ("XGBoost has raised an alarm… keep it or veto it"), asked only on the 190 B
  charts XGBoost alarmed on (62 septic over all mixes). `i_sft` is task I's model on the same prompt.

| B natural-large (2,000, 114 septic) | v6 | Sensitivity | FAR | Vetoes | right / wrong |
|---|---|---|---|---|---|
| XGBoost alone | **0.295** | 0.41 | 0.068 | – | – |
| base, F prompt | 0.290 | 0.40 | 0.062 | 12 | 11 / 1 |
| F-trained, F prompt | 0.274 | 0.39 | 0.056 | 26 | 23 / 3 |
| base, veto prompt | 0.295 | 0.41 | 0.068 | 0 | – |
| F-trained, veto prompt | 0.190 | 0.26 | 0.021 | 105 | 88 / 17 |
| I veto SFT, veto prompt | 0.195 | 0.25 | 0.003 | 142 | 123 / 19 |

| SIRS slice (436, 55 septic) | v6 | Sensitivity | FAR | Vetoes | right / wrong |
|---|---|---|---|---|---|
| XGBoost alone | 0.364 | 0.62 | 0.205 | – | – |
| base, F prompt | 0.377 | 0.62 | 0.19 | 5 | 5 / 0 |
| F-trained, F prompt | 0.342 | 0.58 | 0.18 | 11 | 9 / 2 |
| base, veto prompt | 0.363 | 0.62 | 0.205 | 0 | – |
| F-trained, veto prompt | 0.268 | 0.40 | 0.079 | 60 | 48 / 12 |
| I veto SFT, veto prompt | 0.296 | 0.35 | 0.005 | 91 | 76 / 15 |

- Under v6 a veto pays only if it is right more than about 95% of the time at B's mix: v6 weighs the two classes equally, so one septic chart
  counts 1,886 / 114 = 16.5 times a non-septic one, and a wrong veto (alarm 1 → miss −1.5) moves 2.5 against 2 for a right one (−1 → hold 1).
  Break-even precision ≈ 2.5 × 16.5 / (2.5 × 16.5 + 2) = 95%.
- Every veto set so far is 79–92% right, so every one lowers v6. The base model under the veto prompt never vetoes (it just agrees with XGBoost);
  the only gain, base + F prompt on the SIRS slice (+0.013), rests on 5 vetoes.
- On B balanced (150/150) the vetoes are mostly wrong (F-trained 8 right / 21 wrong, I SFT 9 / 25): the models veto on how a chart looks, and
  late or early septic charts look calm.

## I. Veto SFT (`i-veto/`)

Data (`sepsis/veto_data.py`, `data/i-veto/stats.json`): the 3,360 A-train charts the out-of-fold XGBoost alarms on (28% true alarms), split by
patient into 2,856 train / 504 validation. Target: keep ("alarm") on a septic chart, veto ("hold") on any other, with a templated reason.
LoRA r32 as in D, lr 3e-5, at most 300 steps, eval every 20 steps, stop after 3 evals without improvement.

- Validation loss kept falling (3.42 at step 20 → 0.083 at 300), so no early stop; the step-300 adapter is the best.
- On the veto prompt it vetoes 75% of B's alarms, 87% of them right: it learned the 72% base rate of false alarms, not the v6 trade-off. v6
  0.195 vs XGBoost's 0.295 on B natural-large. Training at the real mix pushes toward vetoing, which v6 punishes; GRPO is meant to undo that.

## I. Veto GRPO (`i-veto/gpt-oss-20b/grpo*`, scored in `i-veto/veto-grpo.json`)

Halo offline GRPO from the veto SFT model on the 2,856 veto train prompts (8 sampled replies each, scored with reward v6: keep a true alarm +1,
veto it −1.5, veto a false alarm +1, keep it −1, unreadable −1.5), DAPO loss, one epoch (237 steps), LoRA r32 on the merged SFT model.

- Run 1 (`grpo/`, lr 2e-5, no KL, negative-token log-prob floor −3) collapsed: parse rate 0.006, so every alarm stood and it scored exactly
  XGBoost. Fix: KL 0.05 to the SFT model, floor −1, lr 5e-6.
- `grpo2-step50/` is checkpoint 50 of the fixed recipe (that run was cancelled at step 62 when its launching client was killed); `grpo3/` is the
  full fixed run (rc 0, 1,258 s, parse rate 1.0, about 50 tokens per answer).

| B natural-large (2,000, 114 septic) | v6 | Sensitivity | FAR | Vetoes | right / wrong |
|---|---|---|---|---|---|
| XGBoost alone | **0.295** | 0.41 | 0.068 | – | – |
| I veto SFT | 0.195 | 0.25 | 0.003 | 142 | 123 / 19 |
| GRPO run 1 (collapsed) | 0.295 | 0.41 | 0.068 | 0 | – |
| GRPO + KL, step 50 | 0.236 | 0.32 | 0.034 | 74 | 64 / 10 |
| GRPO + KL, step 237 | 0.268 | 0.36 | 0.038 | 62 | 56 / 6 |

| SIRS slice (436, 55 septic) | v6 | Sensitivity | FAR | Vetoes | right / wrong |
|---|---|---|---|---|---|
| XGBoost alone | 0.363 | 0.62 | 0.205 | – | – |
| I veto SFT | 0.296 | 0.35 | 0.005 | 91 | 76 / 15 |
| GRPO + KL, step 50 | 0.312 | 0.47 | 0.095 | 50 | 42 / 8 |
| GRPO + KL, step 237 | **0.377** | 0.53 | 0.097 | 46 | 41 / 5 |

| B balanced (150/150) | v6 | Sensitivity | FAR | Vetoes | right / wrong |
|---|---|---|---|---|---|
| XGBoost alone | **0.298** | 0.41 | 0.060 | – | – |
| I veto SFT | 0.205 | 0.25 | 0.000 | 34 | 9 / 25 |
| GRPO + KL, step 237 | 0.273 | 0.37 | 0.033 | 11 | 4 / 7 |

- GRPO moves the right way: from SFT to step 237 the vetoes fall 142 → 62 and their precision rises 87% → 90%, and v6 climbs 0.195 → 0.268.
  It still sits below the ~95% break-even, so on B as a whole it loses 0.027 to XGBoost alone (about half a standard error at n = 2,000 with
  114 septic). On the SIRS mimic slice it beats XGBoost by 0.014, on 46 vetoes; that is within noise.
- On B balanced most of its few vetoes are still wrong (4 / 7): the vetoes that remain lean on non-septic charts' look, which late or early
  septic charts share.
- Cost (Modal billing): run 1 about $1.8 (pipeline estimate $1.77), the cancelled run $0.55, the failed relaunch (stale checkpoint, merged and evaluated by mistake) $0.41, run 3 $2.22.

## J. Hour-by-hour "snooze" replay on B (`j-replay/replay.json`)

`competition/sepsis/replay.py`: every septic B patient (1,142) plus 2,000 seeded non-septic ones; XGBoost (values-only, 0.36) scores every
hour from ICU hour 6 to the end of stay (septic: to onset + 3 h, onset = first SepsisLabel hour + 6). At each of the 45,470 alarm hours the
model keeps or vetoes (`veto_vllm.py`, vLLM greedy, one H100 per model, about 20 min each). A patient is alarmed at the first kept alarm;
detection = first kept alarm from 12 h before to 3 h after onset; earlier = early alarm (no credit); none by onset + 3 h = miss. Base gpt-oss
never vetoes, so it equals XGBoost alone. Alerts per true case counts every kept alarm hour (non-septic scaled to B's 18,858) up to detection.

| Replay, 3,142 B patients | Sensitivity | Early alarm | Median lead | False alarms / patient-day | Non-septic ever alarmed | Alerts / true case | Vetoes (wrong) |
|---|---|---|---|---|---|---|---|
| XGBoost alone (= base gpt-oss) | **0.218** | 0.43 | 3.0 h | 3.20 | 0.32 | 444 | – |
| veto SFT | 0.068 | 0.28 | 3.5 h | **0.60** | **0.02** | 440 | 19,887 (3,236) |
| veto GRPO (step 237) | 0.201 | 0.41 | 3.0 h | 2.36 | 0.29 | **379** | 5,160 (771) |

"Wrong" vetoes silence a septic patient inside the credit window (onset − 12 h onward).

- Hourly XGBoost alarms on 13% of non-septic hours and on every hour past ICU hour ~100 (its `cut` feature), and 43% of septic patients first
  alarm more than 12 h before onset, so strict sensitivity is only 0.22 even before any veto.
- veto SFT snoozes 44% of alarm hours: false alarms fall 81% but sensitivity falls to a third, so alerts per true case do not improve.
- veto GRPO snoozes 11%: false alarms −26%, sensitivity −0.017 (−20 of 249 detections), alerts per true case −15%. It is the only one that
  improves the alert burden per caught case; it still costs some detections.
- Cost: about 2 × 20.4 min of H100 (rc 0 both), roughly $2.7.

## K. Confidence-gated veto (`k-gate/`)

`competition/sepsis/gate.py`: P(veto) = p(hold) / (p(hold) + p(alarm)) on the first decision token (reply forced to open `{"decision": "`;
`veto_vllm.py`). The threshold tau is the lowest P(veto) whose vetoes are at least 95% right on hospital A (the veto SFT's 504 validation
alarms, 150 true; unseen in SFT and GRPO), with at least 20 vetoes, scanning every distinct P(veto) on A. It is then applied unchanged to B,
in the snapshot eval (`snapshot.json`, `veto.py`) and in the J replay (`replay-gated.json`).

| Tuned on A | tau | A vetoes at tau (precision) | A ungated vetoes (precision) |
|---|---|---|---|
| veto SFT | 0.9707 | 40 (0.950) | 431 (0.812) |
| veto GRPO | 0.6792 | 23 (0.957) | 165 (0.867) |

GRPO's P(veto) never exceeds 0.78 on A, so a coarse grid found no 95% point; the exact scan finds one at the top 23 vetoes (thin).

| B natural-large snapshot (2,000, 114 septic) | v6 | Sensitivity | FAR | Vetoes | right / wrong |
|---|---|---|---|---|---|
| XGBoost alone | 0.2947 | 0.412 | 0.068 | – | – |
| veto SFT, ungated | 0.1954 | 0.246 | 0.003 | 142 | 123 / 19 |
| veto SFT, gated | 0.2949 | 0.404 | 0.057 | 22 | 21 / 1 |
| veto GRPO, ungated | 0.2743 | 0.368 | 0.043 | 52 | 47 / 5 |
| veto GRPO, gated | **0.2968** | 0.412 | 0.066 | 4 | 4 / 0 |

SIRS slice (436, 55 septic): XGBoost 0.364, SFT gated **0.378** (15 vetoes, 14 right), GRPO gated 0.369 (2 vetoes), GRPO ungated 0.356.
B balanced 150/150: XGBoost 0.298, SFT gated 0.289 (1 veto, wrong), GRPO gated 0.298 (no vetoes). GRPO ungated here (forced prefix) gets
0.274 with 52 vetoes vs 0.268 with 62 in section I (sampled the usual way); the gap is the forced opening, not a new model.

| Replay, 3,142 B patients | Sensitivity | Median lead | False alarms / patient-day | Non-septic ever alarmed | Alerts / true case | Vetoes (wrong) |
|---|---|---|---|---|---|---|
| XGBoost alone | 0.218 | 3.0 h | 3.20 | 0.318 | 444 | – |
| veto SFT, gated | 0.217 | 3.0 h | 2.89 | 0.313 | 410 | 1,987 (301) |
| veto GRPO, gated | 0.217 | 3.0 h | 3.11 | 0.317 | 436 | 632 (108) |
| veto GRPO, ungated (J) | 0.201 | 3.0 h | 2.36 | 0.289 | **379** | 5,160 (771) |

- The gate keeps the vetoes that hold up: on the B snapshot gated vetoes are 25 / 26 right, so both gated models tie or edge XGBoost
  (+0.0002 and +0.002 v6, far inside noise).
- Hourly, the 95% from A does not carry over: gated vetoes silence a septic patient inside the credit window 15–17% of the time. Most of those
  are not the first kept alarm, so detections barely move (248 → 248 of 1,142 SFT-gated, −1 patient).
- Gated SFT is the cleanest trade in the replay: false alarms −10%, alerts per true case −8%, sensitivity −0.001. Ungated GRPO cuts more
  (−26% false alarms, −15% alerts per case) but loses 8% of detections and 0.02 v6 on the snapshot.
- Cost: none beyond J (P(veto) came from the same runs).
