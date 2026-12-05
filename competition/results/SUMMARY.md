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
  are not the first kept alarm, so detections barely move (249 → 248 of 1,142 with SFT gated).
- Gated SFT is the cleanest trade in the replay: false alarms −10%, alerts per true case −8%, sensitivity −0.001. Ungated GRPO cuts more
  (−26% false alarms, −15% alerts per case) but loses 8% of detections and 0.02 v6 on the snapshot.
- Cost: none beyond J (P(veto) came from the same runs).

# Dec 5: the official 2019 utility (L, M, N) and simulated units

Every number here is the PhysioNet 2019 normalized utility, computed by the Challenge's `evaluate_sepsis_score.py` (vendored unchanged in
`competition/sepsis/`) or by the vectorized form in `official.py`, which matches it to four decimals wherever both ran. Reference points:
the 2019 winner scored 0.43 on the hidden A/B test sets (trained on A+B) and −0.12 on the unseen hospital C. We train on A only.

## L. Hourly XGBoost without the ICU hour (`sepsis/models/xgb-hourly/`)

`official.py train`: every hour of every A-train stay (16,269 patients, 630,917 rows), label = that hour's SepsisLabel. Values only: last,
min, max and mean of each measured variable over the past 24 h, plus age and sex; no ICULOS, no HospAdmTime, no measurement counts. The
threshold maximizes out-of-fold utility on A-train (GroupKFold 5): 0.44, OOF utility 0.258, OOF AUROC 0.726, alarms on 25% of hours.

## M. Every system hour by hour on one B sample (`m-official/m.json`)

Sample: all 1,142 septic B patients and the J replay's 2,000 seeded non-septic ones, every hour of each stay (septic stays cut at
t_sepsis + 3, which leaves the utility unchanged). The LLM alone is asked every 2nd hour and its answer carried to the hour between (71,833
prompts); vetoes are asked at the 29,147 XGBoost alarm hours. Decision = the greedy first decision token. "Utility at B's mix" reweights the
controls to B's 18,858 non-septic patients; the sample itself is 36% septic, which rewards alarming.

| B sample, 3,142 patients | Official utility | Utility at B's mix | AUROC | Sensitivity | False alarms / patient-day | Alerts / true case |
|---|---|---|---|---|---|---|
| XGBoost alone | 0.279 | **0.075** | 0.607 | 0.229 | 2.81 | 375 |
| base gpt-oss alone | 0.367 | 0.038 | 0.629 | 0.265 | 4.55 | 503 |
| D-trained gpt-oss alone | 0.498 | −0.040 | 0.613 | 0.267 | 7.43 | 831 |
| veto SFT on XGBoost (29,084 vetoes) | 0.001 | 0.001 | – | 0.011 | 0.002 | 9 |
| veto GRPO on XGBoost (6,902 vetoes) | 0.221 | 0.071 | – | 0.215 | 2.06 | **295** |

- The official column ranks the systems by how often they alarm (D alarms on 44% of hours, base 28%, XGBoost 25%); at B's mix the order
  reverses. XGBoost's 0.075 sits between the winner's 0.43 (seen hospitals) and −0.12 (unseen hospital), as expected for A-only training.
- Veto GRPO comes within 0.004 of XGBoost with 27% fewer false alarms. Veto SFT, trained on the old XGBoost's scores (threshold 0.36),
  vetoes almost every alarm of the new one (0.44): a veto model is tied to the scorer it was trained behind.
- Veto rows carry no AUROC of their own: their ranking is built from the XGBoost score.
- Cost: 64 min of H100, about $4.9.

## Simulated units (`units/units.json`, plan "Evaluation design")

`units.py` resamples the M patients into units the way real units differ (weight 4 on the favored patients; flu season: septic × 2), with
the controls reweighted to B's mix. Each unit: 200 seeded draws of 500 patients, every system on the same draws. Alerts per nurse per
shift = alarm hours per patient-hour × 12 h × 2 patients per nurse (every hour an alarm stands counts). Mean utility (5th–95th percentile
over draws); "beats" is the share of draws where the system's utility exceeds XGBoost's on the same patients.

| Unit (septic rate) | XGBoost | base alone (beats) | D alone (beats) | veto GRPO (beats) | Alerts / nurse / shift: XGB, base, D, GRPO |
|---|---|---|---|---|---|
| Typical B (5.7%) | 0.055 (−0.10–0.19) | 0.032 (40%) | −0.068 (14%) | 0.056 (47%) | 3.2, 4.9, 8.2, 2.4 |
| Older, >75 (5.7%) | 0.066 | 0.058 (49%) | −0.047 (15%) | 0.062 (48%) | 3.1, 4.7, 7.8, 2.3 |
| Younger, <50 (5.8%) | 0.074 | 0.004 (20%) | −0.086 (8%) | 0.069 (46%) | 3.2, 5.0, 8.5, 2.4 |
| Surgical-heavy (5.9%) | 0.068 | −0.032 (19%) | −0.097 (10%) | 0.073 (54%) | 3.8, 6.2, 9.1, 2.8 |
| Medical-heavy (5.7%) | 0.024 | **0.068 (67%)** | −0.122 (12%) | 0.028 (59%) | 3.4, 4.4, 8.3, 2.5 |
| Flu season (10.8%) | 0.192 (0.10–0.28) | 0.222 (68%) | **0.255 (81%)** | 0.156 (1%) | 3.5, 5.2, 8.7, 2.6 |

Veto SFT scores about 0.001 in every unit (it vetoes nearly every alarm). Sensitivity barely moves by unit (XGBoost 0.22–0.26).

- **Age and unit type do not change B's septic rate**: 5.7% over 75, under 50 and between; MICU 5.6%, SICU 6.1%. Only flu season moves it.
  The units still differ in who is sick, and that reorders the systems.
- One 500-patient unit (about 28 septic) is too small to rank systems: XGBoost's own utility spans −0.10 to 0.19 across draws. Paired
  draws are what separate them.
- The base model wins on medical-heavy units and loses on surgical-heavy ones; XGBoost is the reverse. D-trained wins only when sepsis is
  twice as common (flu season), the same alarm-happy bias the enriched M sample rewarded.
- Veto GRPO is the steadiest: within ±0.005 of XGBoost in every normal unit with 25% fewer alerts per nurse; at a doubled septic rate its
  vetoes cost 0.036.

### Unit base rate in the prompt (`units/rate-base.json`, `units/rate-d.json`)

`units.py stage-rate`: the LLM-alone prompts of a seeded subset (200 septic + 400 non-septic M patients, 13,352 asked hours) with "This
unit's usual sepsis rate is about X%." added before the chart, X = 3, 6, 12; scored on the same simulated units drawn from the subset. No
retraining. 2 × 13 min of H100, about $2.0.

| Subset, 13,352 hours | base: alarm share | base: utility typical B / flu | D: alarm share | D: utility typical B / flu |
|---|---|---|---|---|
| no rate line | 0.269 | 0.029 / 0.208 | 0.468 | −0.096 / 0.227 |
| "about 3%" | 0.240 | 0.053 / 0.211 | 0.452 | −0.062 / 0.239 |
| "about 6%" | 0.253 | **0.058 / 0.222** | 0.438 | −0.042 / 0.244 |
| "about 12%" | 0.263 | 0.035 / 0.214 | 0.438 | −0.047 / 0.240 |
| XGBoost on the same draws | – | 0.081 / 0.199 | – | 0.081 / 0.199 |

- Any rate line makes both models alarm less, which is what lifts utility. Base orders its alarms the right way with X (3% < 6% < 12%), but
  quadrupling the stated rate moves its alarm share by only 2.3 points; D does not order them at all.
- Telling the flu-season unit its true, doubled rate (12%) does not beat "about 6%" for either model. The line acts as a generic calm-down
  nudge, not as a threshold the model adjusts. Base with "about 6%" still trails XGBoost in a typical unit (−0.022 paired) and wins on
  medical-heavy units (+0.059) and flu season (+0.024).

## N. Port of the 2019 winner (`sepsis/signature_entry.py`, `m-official/m-signature.json`)

Morrill et al., "Can I get your Signature?", rebuilt from their code (clone read only) on our A-train split and scored on the M sample and
the simulated units. Their features per hour: 8 h counts of each lab and Temp (before forward fill), forward-filled values, ShockIndex,
partial SOFA, BUN/creatinine, 7 h 2nd and 3rd moments and 6 h max/min of the vitals, and the depth-3 logsignature of the lead-lag path
over 7 h for BUN/CR, partial SOFA, MAP, HR and SBP (computed in numpy; `signatory` does not install here). Target: each hour's utility gain
from alarming (u_alarm − u_hold), LightGBM regressor (500 trees, lr 0.05; their tuned parameters are not in the repo), threshold on
out-of-fold A-train utility. Their `hospital` column is dropped. "No time" also drops ICULOS and HospAdmTime, as L's XGBoost does.

| | OOF utility, A-train | Official utility, M sample | **Utility at B's mix** | AUROC (hourly) | Sensitivity | False alarms / patient-day | Alerts / true case |
|---|---|---|---|---|---|---|---|
| XGBoost alone (L) | 0.258 | 0.279 | 0.075 | 0.607 | 0.229 | 2.81 | 375 |
| 2019 winner port | 0.390 | 0.511 | **0.155** | 0.657 | 0.297 | 4.92 | 524 |
| 2019 winner port, no time | 0.313 | 0.451 | **0.117** | 0.664 | 0.322 | 4.60 | 431 |

Simulated units, same 200 paired draws as above: mean utility (share of draws beating XGBoost), alerts per nurse per shift.

| Unit | XGBoost | port | port, no time | Alerts / nurse / shift: XGB, port, no time |
|---|---|---|---|---|
| Typical B | 0.055 | **0.147 (80%)** | 0.105 (70%) | 3.2, 5.8, 5.2 |
| Older | 0.066 | 0.154 (79%) | 0.115 (70%) | 3.1, 5.4, 5.0 |
| Younger | 0.074 | 0.117 (67%) | 0.079 (51%) | 3.2, 6.2, 5.5 |
| Surgical-heavy | 0.068 | 0.083 (58%) | 0.053 (45%) | 3.8, 6.9, 6.3 |
| Medical-heavy | 0.024 | 0.141 (88%) | 0.122 (87%) | 3.3, 5.6, 5.0 |
| Flu season | 0.192 | 0.348 (99%) | 0.298 (94%) | 3.5, 6.5, 5.6 |

- The port doubles XGBoost's utility at B's mix (0.155 vs 0.075) and beats it in every unit, without the ICU hour too (0.117). It is the
  strongest system we have, and the bar an LLM entry has to clear, not XGBoost.
- It wins by alarming more and earlier, not by alarming less: 41% of M hours (XGBoost 25%), false alarms 4.9 vs 2.8 per patient-day,
  about 80% more alerts per nurse. Training on the utility gain puts its alarms in the hours the metric pays for (85% of septic patients
  alarmed by onset + 3 h, vs 66%).
- The time columns are worth 0.04 of its 0.155; the rest comes from the features (counts, signatures, moments) and the utility target.
- Local CPU, about 2 min of training per variant, $0.

### Shortcut check on the port: removing measurement counts and missingness (`m-signature-clean.json`, `units-signature-clean.json`)

Two further ablations on `signature_entry.py` (A-train only, same LightGBM): `port_nocounts` drops `ICULOS`, `HospAdmTime` and all 28 8 h measurement-count columns (`--no-time --no-counts`); `port_clean` also fills every `NaN` with A-train medians (`--impute`), removing all missingness splitting as `xgb-hourly` does (values, rolling stats and signatures only, 94 dense features).

| Screener | OOF utility, A-train | **Utility at B's mix** | AUROC | Sensitivity | False alarms / pt-day | Alerts / nurse / shift (typical B) | Beats XGB (typical B) |
|---|---|---|---|---|---|---|---|
| XGBoost alone (L) | 0.258 | 0.075 | 0.607 | 0.229 | 2.81 | 3.19 | – |
| 2019 port (full) | 0.390 | 0.155 | 0.657 | 0.297 | 4.92 | 5.81 | 80.5% |
| 2019 port, no time | 0.313 | 0.117 | 0.664 | 0.322 | 4.60 | 5.18 | 69.5% |
| 2019 port, no time, no counts | 0.296 | **0.130** | 0.661 | 0.321 | 4.39 | 5.02 | 73.5% |
| **2019 port, clean (no time, no counts, median-imputed)** | 0.273 | **0.105** | 0.654 | 0.315 | 4.84 | 5.43 | 66.0% |

Simulated units (same 200 paired draws, mean utility and share beating XGBoost): `port_clean` scores typical B 0.090 (66%), older 0.106 (72%), younger 0.081 (54%), surgical-heavy 0.035 (40.5%), medical-heavy 0.114 (84%), flu season 0.293 (94.5%).

- Dropping the 8 h measurement counts actually *improves* hospital B transfer (0.117 → 0.130) while lowering A-train OOF (0.313 → 0.296): those counts overfit hospital A's ordering cadence.
- Removing all missingness splitting too (`port_clean`) still scores **0.105** at B's mix (+0.030 over XGBoost's 0.075), with 4.84 false alarms/pt-day (5.43 alerts/nurse/shift) — clean of time, count and missingness shortcuts, and adopted as the pinned screener (`models/signature-clean`, 1.46 MB). Cost: $0 (local CPU).

# Dec 5: Veto behind the clean signature screener (O), calibrated D alone (P), judges' eval (Q), and general skills (R)

## O. Hourly veto SFT + GRPO behind `signature-clean` (`port-veto/`, `score-live-v6-r1b.json`)

Training data (`sepsis/veto_port_data.py`, `port-veto/data-stats.json`): 5-fold GroupKFold OOF alarms of `signature-clean` on A-train (167,193 alarm rows across 9,410 patients; 7.29% true alarms inside `t_sepsis - 12 .. t_sepsis + 3`). Taking every 3rd alarm hour per patient gives 53,091 train rows (8,469 patients; 3,735 true / 49,356 false, 7.04%) and 6,036 held-out validation rows (941 patients); zero overlap with hospital B (47,979 alarm hours across 1,950 M-sample patients). Balanced warm-start `sft-train-bal.jsonl` uses all 3,735 true + 3,735 random false train alarms.

Two load-bearing findings:
1. **Attention sinks (critical):** Halo 1.3.0's `sft.py` defaults to `reset_sinks: true` on `gpt-oss-20b`, writing `dtype.min` into all 24 layers' attention sinks during training and merge (`"gpt_oss_attention_sinks": "neutralized"`). Served in vLLM, those checkpoints collapse on `eval/general_check.py` (0.895 → 0.065–0.100, 0% math/tools) and lose clinical discrimination (A-val AUROC 0.48–0.51). Switching to `halo:blackwell-1.3.0` (1× B200) with **`reset_sinks: false` + `attn_implementation: flash_attention_4`** keeps pretrained sinks live and frozen: `general_check` recovers to **0.815–0.840** (tools 1.00, IFEval 0.94–0.98, MMLU 0.68–0.70) and veto utility jumps sharply.
2. **Operating point via GRPO class balance:** Real-mix SFT (7% true) learns the base rate and vetoes 100% of alarms. Starting from live-sinks balanced SFT (`sft-live`, 300 steps, lr 3e-5) and running 1 round of Halo 1.3.0 offline GRPO with reward v6 (DAPO, `kl_beta=0.08`, `min_log_prob=-1.0`, `reset_sinks=false`, FA4):
   - `grpo-live-v6-r1` (60/40 true/false, 300 groups, lr 3e-6): beats `signature-clean` in **all 6 simulated units** (including flu season), raising sensitivity (0.3161 vs 0.3152) with 6% fewer alerts.
   - `grpo-live-v6-r1b` (50/50 true/false, 240 groups, lr 2e-6): reaches **`+0.1275` utility at B's mix** (+0.0222 over `signature-clean`) while cutting false alarms by **60.3%** and alerts per nurse per shift by **58.2%** (2.27 vs 5.43), beating `signature-clean` across all 5 normal hospital B units.

| System (behind `signature-clean`, M sample 3,142 B pts) | Utility at B's mix | Sensitivity | FA / pt-day | Alerts / nurse / shift (typical B) | Paired wins vs screener | SIRS look-alike FA red. | Parse / cites # | General check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Screener alone (`signature-clean`) | +0.1053 | 0.3152 | 4.84 | 5.43 | – | 0.0% | – | – |
| Base `gpt-oss-20b` veto (49 vetoes) | +0.1052 | 0.3144 | 4.83 | 5.42 | 83.5%* | −0.1% | 85.7% / 96.2% | **0.895** |
| Real-mix SFT (Hopper, sinks off) | +0.0000 | 0.0000 | 0.00 | 0.00 | 17.5% | −100% | 100% / 100% | 0.065 |
| `grpo-v6-r1` (Hopper, sinks off) | +0.1092 | 0.3109 | 4.30 | 4.86 | 59.5% | −10.9% | 98.7% / 100% | 0.085 |
| `sft-live` (Blackwell FA4, sinks live) | +0.1158 | 0.2513 | 1.40 | 1.68 | 61.0% | −68.7% | 100% / 100% | 0.840 |
| `grpo-live-v6-r1` (Blackwell, 60/40) | +0.1163 | **0.3161** | 4.54 | 5.11 | **83.5%** | −5.1% | 100% / 100% | 0.815 |
| **`grpo-live-v6-r1b` (Blackwell, 50/50)** | **+0.1275** | 0.2750 | **1.92** | **2.27** | **67.0%** | **−57.5%** | **100% / 100%** | **0.830** |

*\*Base vetoes 0.1% of alarms, so draws differ by ~0.0001.*

Simulated units (200 paired draws of 500 patients, mean utility and share beating `signature-clean`, alerts/nurse/shift):

| Unit | `signature-clean` | `grpo-live-v6-r1` (wins) | `grpo-live-v6-r1b` (wins) | Alerts / nurse / shift: scr, r1, r1b |
|---|---|---|---|---|
| Typical B (5.7%) | +0.0900 | +0.1017 (83.5%) | **+0.1227 (67.0%)** | 5.43, 5.11, **2.27** |
| Older, >75 (5.7%) | +0.1057 | +0.1173 (84.0%) | **+0.1325 (65.5%)** | 5.21, 4.91, **2.12** |
| Younger, <50 (5.8%) | +0.0813 | +0.0918 (83.0%) | **+0.1000 (59.0%)** | 5.82, 5.49, **2.52** |
| Surgical-heavy (5.9%) | +0.0353 | +0.0543 (95.0%) | **+0.1183 (88.5%)** | 6.52, 6.17, **2.87** |
| Medical-heavy (5.7%) | +0.1135 | **+0.1220 (77.0%)** | +0.1216 (50.0%) | 5.19, 4.90, **2.19** |
| Flu season (10.8%) | +0.2932 | **+0.2933 (54.5%)** | +0.2067 (2.0%) | 5.88, 5.56, **2.56** |

- SIRS look-alike slice (non-septic B patients meeting SIRS ≥ 2): `signature-clean` 5.82 FA/pt-day (60.6% ever alarmed); `grpo-live-v6-r1b` **2.47 FA/pt-day (−57.5%)**, 48.3% ever alarmed, SIRS-hour false alarms −45.3%.
- White Circle policy term GRPO rounds (`grpo-live-wc-r1/r2`) are wired (`whitecircle_policies.json`, `score_wc_groups.py` at ≤4.5 checks/s, rollout candidates staged on `halo-runs`) and pending a valid `WHITECIRCLE_API_KEY` + `environment_id`.

## P. Calibrated D-trained gpt-oss alone (`cal-d/cal-d.json`, `sepsis/calibrate_d.py`)

`d/gpt-oss-20b/merged` (from Task D, trained 50/50 on A-train) scored every 2nd hour on 968 held-out A-test stays (368 septic + 600 controls, 22,319 prompts, $0.71 Modal). Tuning `P(alarm)` threshold on A-test utility at A's real 9.05% mix gives **`tau = 0.66`** (A-test utility 0.136 → 0.265). Applied unchanged to hospital B:

| System (B sample, 3,142 pts) | Utility at B's mix | Typical B utility (beats XGB) | Sensitivity | FA / pt-day | Alerts / nurse / shift | Cost |
|---|---:|---:|---:|---:|---:|---:|
| D-trained alone, uncalibrated (0.50) | −0.0401 | −0.0678 (13.5%) | 0.2671 | 7.43 | 8.17 | – |
| **D-trained alone, A-test calibrated (0.66)** | **+0.1898** | **+0.1914 (92.0%)** | 0.1576 | **2.11** | **2.86** | **$0.71** |

- Confirmed on exact `evaluate_sepsis_score()` (typical B seed 0: utility 0.1951, AUROC 0.717).
- **Caveats:** (1) `d` was trained with neutralized sinks (`reset_sinks: true`, not suitable for general-skills scoring) and sees `up to hour {cut}` in the chart header, alarming on 78% of non-septic hours past hour 100 — though it still leads every tabular baseline on `cut <= 48h` (−0.047 vs −0.115 XGB / −0.162 `signature-clean`) and `cut <= 72h` (+0.016 vs −0.057 / −0.073); (2) strict first-alarm sensitivity is lower (0.158) due to 42.3% early alarms (>12 h).

## Q. Judges' eval command verification (`sepsis/judge_eval.py`, `judge-eval/`)

Single command (`python competition/sepsis/judge_eval.py --model <MODEL> --seed <S> --out /tmp/sepsis-eval`): draws 3,000 fresh distinct hospital B patients via `sample_unit`, runs pinned `models/signature-clean` (pure-NumPy LightGBM evaluator `lgbm_numpy.py`, bit-identical `max_abs_diff = 0.0`, zero extra installs), consults `--model` via vLLM (or `--base-url`), and runs vendored `evaluate_sepsis_score()`. Verified on 1× H100 (seed 0, 24,361 alarms, $2.19 Modal for both):

| Model (seed 0, 3,000 fresh B pts) | Official utility | Δ vs screener | Sensitivity | FA / pt-day | Alerts / nurse / shift | Vetoes (prec) | Parse | Runtime (1× H100) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Screener alone (`signature-clean`) | +0.1033 | – | 0.3353 | 4.68 | 5.23 | 0 | – | 7.8 s |
| Base `gpt-oss-20b` veto | +0.1028 | −0.0005 | 0.3294 | 4.68 | 5.22 | 33 (93.9%) | 85.3% | 13.1 min |
| **`grpo-live-v6-r1` veto** | **+0.1138** | **+0.0105** | **0.3353** | **4.41 (−5.8%)** | **4.95 (−5.4%)** | **1,307 (97.6%)** | **100%** | **12.2 min** |

## R. General-skills regression check (`eval/general_check.py`, `general/`)

200 seeded items (seed 0: 50 arithmetic, 50 IFEval, 50 MMLU, 50 tool calls) served via `vllm serve` on 1× H100 (~3 min, ~$0.22/model):

| Model | Sinks policy | Arithmetic | IFEval | Knowledge (MMLU) | Tools (valid JSON) | **Overall** |
|---|---|---:|---:|---:|---:|---:|
| Base `gpt-oss-20b` | live | 1.00 | 0.96 | 0.62 | 1.00 (1.00) | **0.895** |
| Real-mix SFT (Hopper) | neutralized | 0.00 | 0.24* | 0.10* | 0.00 (0.00) | 0.065 |
| `grpo-v6-r1` (Hopper) | neutralized | 0.00 | 0.24 | 0.10 | 0.00 (0.00) | 0.085 |
| `sft-live` (Blackwell FA4) | **live** | 0.68 | **0.98** | **0.70** | **1.00 (1.00)** | **0.840** |
| `grpo-live-v6-r1` (Blackwell FA4) | **live** | 0.64 | 0.94 | 0.68 | **1.00 (1.00)** | **0.815** |
| **`grpo-live-v6-r1b` (Blackwell FA4)** | **live** | **0.66** | **0.96** | **0.70** | **1.00 (1.00)** | **0.830** |

Total Modal spend for all Dec 5 port-veto runs (Tasks 2, 4, 5, 6): **$32.23** ($28.75 Task 2, $0.89 Task 4, $2.19 Task 5, $0.58 Task 6).
