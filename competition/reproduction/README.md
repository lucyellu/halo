# Reproduce the White Circle sepsis submission

Run these commands from the root of a checkout that contains this directory. The selected model is `grpo-wc3-live-r1`. [Pinned inputs](inputs.json) records the Halo base and stock evaluator revisions, model and tokenizer revisions, SFT adapter and scored-group revision, image digests, and SHA-256 hashes of the charts, preprocessing code, screener, scorer and template. Use a Git commit permalink when sharing a checkout. The evaluation records the running checkout's commit when Git is available.

## Audit the recorded results

This command uses Python 3.11 and the standard library. It needs a new output directory, takes a few seconds, and costs no API or GPU credits.

```bash
python3 competition/sepsis/reproduce.py recorded --out /tmp/sepsis-recorded
```

Expect `Completed recorded` and `/tmp/sepsis-recorded/results.json`. Under `recorded.headline`, mean utility is **0.0867** for the screener, **0.0866** for the base veto, and **0.1129** for the trained veto. The same output gives **23.6%** fewer false alarms versus the base veto, **97.0%** pooled veto precision, and **80.4% to 79.4%** alerted by onset plus three hours versus the screener. Means use the three stored seed summaries, utility SD is the sample SD, and precision pools veto counts across seeds.

[Results manifest](results.json) maps the writeup tables and their rows to source files, result fields, commands where available, and evaluation settings. JSON source fragments are JSON Pointers. The original headline results are the six `summary.json` exports under [judge-eval](../results/judge-eval/). [Run records](run-records.json) trace the original evaluations to their Modal runs, including the available timing lines. The seed-0 stock-image run and the anonymous public-weights run have their own summaries. The historical summaries record the model names or paths and timings available at the time. The pinned public revisions and image digests identify the rerun environment.

## Independent Hugging Face Jobs rerun

On one H200, the pinned public checkout reproduced all three screener scores. Mean utility was 0.0865 for the base veto and 0.1142 for the trained veto. The trained veto reduced false alarms by 23.7% and had 97.0% pooled veto precision. The six runs took 65.6 minutes of evaluation. [Per-seed scores, cohort hashes and run provenance](../results/judge-eval/hf-h200-three-seed.json)

## Verify the Hospital B screener on CPU

Install NumPy in an isolated Python 3.11 environment if needed (`python3 -m pip install numpy==2.3.4`).

```bash
python3 competition/sepsis/reproduce.py screener --out /tmp/sepsis-screener
```

Allow a few minutes for all three draws. Expect exact matches across the saved screener metrics, including utility **0.1033**, **0.1006**, **0.0561**, and alarm counts **24,361**, **24,758**, **25,656**. Each draw has 3,000 distinct Hospital B patients. Across draws, 9,000 evaluation slots represent 7,750 unique patients. Cohort SHA-256 values use the sorted patient IDs, one UTF-8 ID per line with a final LF. The same format fingerprints the complete A and B pools. The three draw hashes were reconstructed from the pinned chart archive and sampler and checked against the saved screener results.

The [submission tests](../sepsis/test_submission.py) also cover A/B separation, NumPy/LightGBM parity, chart packing, reward parsing and manifest validity. They require NumPy, pandas, PyArrow, LightGBM, PyYAML, pytest and the upstream `halo/competition` Git ref. Versions used in the local verification were Python 3.11.8, NumPy 2.3.4, pandas 2.3.3, PyArrow 23.0.1, LightGBM 4.7.0, PyYAML 6.0.3, and pytest 9.0.2. On a fresh clone the test for local training JSONLs skips until those inputs are staged.

```bash
git fetch https://github.com/whitecircle/halo.git competition:refs/remotes/halo/competition
python3 -m pytest -q competition/sepsis/test_submission.py competition/sepsis/test_reward.py
```

## Paired Hospital B replay

The [paired results](paired-hospital-b.json) cover the fixed historical replay cohort of all 1,142 septic stays and 2,000 sampled non-septic stays. Utility is reweighted to the full Hospital B prevalence of 5.71%. False alarms are counted per non-septic patient-day. The timely-alert metric counts septic stays with any alarm by onset plus three hours.

Both higher-threshold controls are evaluated out of fold. In each of five patient folds, calibrate on the other four. The first comparator uses the highest cutoff that reaches the trained veto's timely-alert count. The second uses the lowest cutoff that stays within the trained veto's false-alarm budget among non-septic stays. Apply both cutoffs to the held-out patients. Paired percentile intervals use 10,000 stratified patient bootstrap draws, shared across systems, and hold the fitted cutoffs fixed. This is a retrospective within-hospital comparison. Hospital B also informed checkpoint selection.

Regenerate the aggregate with the archived hourly screener scores and saved veto replies. Those historical inputs reside in the local replay archive. The generated JSON records their SHA-256 hashes, cutoff fits, point estimates, and paired intervals. This analysis uses CPU only.

```bash
python3 competition/sepsis/paired_hospital_b.py \
  --hours data/m-official/hours.csv \
  --screener data/m-official/signature-clean.csv \
  --base data/port-veto/eval-base/b-veto.jsonl \
  --trained data/port-veto/eval-grpo-wc3-live-r1/b-veto.jsonl \
  --out /tmp/paired-hospital-b.json
```

The six [ward stress tests](../results/port-veto/score-wc3-live.json) pair both systems on each of 200 draws of 500 stays from this fixed Hospital B cohort. The eICU demo check was a data coverage audit. We joined the release's `patient` and `microLab` tables by ICU stay. Of 2,520 stays, 64 had recorded microbiology and 29 listed a culture site containing `blood`. Model evaluation with verified sepsis-onset labels remains pending.

## Run the full three-seed evaluation on one H100

Use an x86-64 Linux machine with Docker, NVIDIA Container Toolkit, Python 3 and about 100 GB of free space for the cached base and trained BF16 checkpoints and image. Choose a new output directory on a mounted scratch volume. The launcher fetches the pinned Halo 1.3.0 vLLM image and public models anonymously. The image digest fixes the GPU dependencies, and `results.json` records the exact installed package versions.

```bash
bash competition/reproduction/run_gpu.sh /scratch/sepsis-three-seed
```

The six vLLM runs take about **75 minutes on one H100** from the saved timings, plus cold downloads and container startup. Budget about **1.25 H100-hours** plus startup. The historical seed-0 base-and-trained evaluation was billed **$2.19** on Modal. Three similarly billed pairs would cost about **$6.60** at that historical rate. If the container is already running, invoke `python3 competition/sepsis/reproduce.py gpu --out /scratch/sepsis-three-seed` directly. Add `--seed 0` to that command for one pair. The separately documented competition seed-0 rerun used about 23 minutes with cached weights.

The launcher writes `run/results.json` and six directories such as `run/trained-s0/`, each with `summary.json`, `replies.jsonl` and `run.log`. Each summary includes the cohort hash. Each reply row links the alarm-hour case ID to parsed status, decision, veto probability and model text. The report gives both the historical and rerun metrics. The screener must match exactly. Fresh public-weight model metrics can vary from the original generation runs. For seed 0 the original trained utility was 0.1215, the stock-image rerun scored 0.1201, and the anonymous public-weights rerun scored 0.1185. Use those records to interpret rerun differences.

## Inspect the partner audits

The [White Circle replay](whitecircle-case.md) shows a single held-out alert before and after the third policy was added. The [blinded explanation audit](partner-audit.md) compares the base and submitted models using Nebius and OpenRouter judges and synthetic controls grounded in the Firecrawl sources.

## Replay White Circle scoring without credentials

```bash
python3 competition/sepsis/reproduce.py whitecircle --out /tmp/sepsis-whitecircle
```

Expect the saved example's eight combined rewards to match, including **0.7** for a candidate with clinical reward 1.0 and one policy flag out of two. The example includes a failed API check that retains its clinical reward. The replay verifies the combination step with recorded verdicts.

The [policy definitions](../sepsis/whitecircle_policies.json) cover a missing chart-value citation, a reason contradicting the keep/veto decision, and a veto that overlooks severe organ dysfunction or shock. The first two were used in rounds 1 and 2. The third was added for the submitted checkpoint. The [scoring script](../sepsis/score_wc_groups.py) submits the prompt messages and each candidate completion with White Circle SDK 0.1.0. For a completed check, the score is one minus the fraction of returned policies that flagged it. The training reward is `round(clinical_reward + weight * (score - 1), 6)`, with weight 0.60 for two policies and 0.75 for three. A failed check uses the clinical reward. Only groups whose combined rewards differ are kept for GRPO.

- Raw rollout JSONL has `case_id`, `prompt`, `completions`, `v6_rewards`, `true_alarm` and `mixed_v6`. A prompt or completion is a list of chat messages. The three-policy rollout used seed 202 and eight candidates per prompt.
- Scorer detail JSONL adds `wc` verdicts and combined `rewards` in completion order. The [recorded example](whitecircle_example.json) uses this format. The round statistics and both held-out policy audits are linked from the results manifest.
- The pinned public `wc3-scored-groups.jsonl` contains 683 retained Halo training groups, each with `prompt`, `completions` and `rewards`. These groups and the original SFT adapter are sufficient to replay training without the Policy API. On one B200 in the pinned Blackwell image, run `bash competition/sepsis/train_halo_local.sh`. The historical GRPO training stage took about 25 minutes, plus checkpoint merge and download time.

## If something fails

- Serve gpt-oss on Halo's vLLM image with `--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss`; without them the reasoning stays in the reply. `judge_eval.py` renders its own prompt and needs neither.
- Keep `reset_sinks: false` when training gpt-oss. With `true`, Halo overwrites the attention sinks and general skills collapse.
- Set `HF_TOKEN` if a model or dataset download fails with a rate-limit or access error.
