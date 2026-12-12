# Sepsis alarm veto for gpt-oss-20b

We post-train an LLM, gpt-oss-20b, to predict sepsis onset from hourly ICU time series: a screening model raises alarms, and the LLM reads the patient's chart and keeps or vetoes each alarm, scored with the official PhysioNet/CinC 2019 utility.

Entry to White Circle's [Halo post-training competition](https://github.com/whitecircle/halo/tree/competition), track `ft-gpt-oss`. This is a research demo and makes no clinical claim.

**[Writeup on Hugging Face](https://huggingface.co/spaces/lucy143/halo-sepsis-veto)** · [Model](https://huggingface.co/lucy143/gpt-oss-20b-sepsis-veto) · [Training data](https://huggingface.co/datasets/lucy143/halo-sepsis-veto-training) · [Interactive demo](https://catching-sepsis-sooner.lovable.app) · [Submission manifest](competition/submission.yaml)

## Results

Official PhysioNet/CinC 2019 normalized utility from the Challenge's `evaluate_sepsis_score.py`, vendored unchanged. Higher is better. Held-out Hospital B, three seeds × 3,000 patients each, 1× H100, greedy decoding. Mean ± sample SD.

| System | Utility, 3-seed mean | Seeds 0 / 1 / 2 | False alarms per patient-day | Septic patients alerted by onset + 3 h |
|---|:-:|:-:|:-:|:-:|
| LightGBM screener alone (no LLM) | 0.0867 ± 0.0265 | 0.1033 / 0.1006 / 0.0561 | 4.71 | 80.4% |
| Base gpt-oss-20b as veto (not trained) | 0.0866 ± 0.0262 | 0.1028 / 0.1007 / 0.0564 | 4.70 | 80.0% |
| Earlier two-policy model `wc-r1` (not submitted) | 0.1160 ± 0.0015 | 0.1177 / 0.1156 / 0.1148 | 2.21 | 74.0% |
| **Submitted model `grpo-wc3-live-r1`** | **0.1129 ± 0.0238** | **0.1215 / 0.1311 / 0.0860** | **3.60** | **79.4%** |

- Each false alarm costs a bedside recheck, and repeated false alarms cost trust in the alarm. Against the base veto, the submitted model raises mean utility by 30.3% and cuts false alarms by 23.6%. 97.0% of the alarms it vetoed were false alarms, pooled over seeds.
- The cost: 79.4% of septic patients were alerted by onset + 3 h, against 80.4% for the screener alone, about 1 in 100.
- `wc-r1` scored higher utility but vetoed too many alarms, so only 74.0% of septic patients were alerted by onset + 3 h. A third White Circle policy, against vetoes that ignore shock or severe organ dysfunction, fixed that, and we submitted that model instead.
- An independent rerun from the public weights on Hugging Face Jobs (1× H200) matched the screener on all three seeds and scored **0.0865** for the base veto and **0.1142** for the trained one, with 23.7% fewer false alarms ([record](competition/results/judge-eval/hf-h200-three-seed.json)).
- These scores come from draws of the public Challenge training set B. The 2019 leaderboard used hidden test sets, so the two can't be compared.

Sources: [`competition/results/judge-eval/`](competition/results/judge-eval/) holds one `summary.json` per model and seed. The paired replay, ward stress tests, policy audits and general-skills check are in [`competition/submission.yaml`](competition/submission.yaml) and [`competition/results/SUMMARY.md`](competition/results/SUMMARY.md).

## From XGBoost to the veto

Every row below is scored on one fixed Hospital B sample: all 1,142 septic stays and 2,000 non-septic ones, with utility reweighted to Hospital B's 5.7% sepsis rate. We used this sample to choose each next step, so the three-seed table above is the held-out result.

| Step | System | Utility at B's mix | False alarms per patient-day | Alerted by onset + 3 h |
|:-:|---|:-:|:-:|:-:|
| 1 | XGBoost on hourly values, without ICU-stay time | 0.0753 | 2.81 | 66.2% |
| 2 | gpt-oss-20b alone, untrained | 0.0377 | 4.55 | 76.4% |
| | gpt-oss-20b alone, after SFT to predict sepsis | −0.0401 | 7.43 | 84.7% |
| 3 | gpt-oss-20b GRPO veto behind XGBoost | 0.0711 | 2.06 | 62.7% |
| 4 | Port of the 2019 winner: Morrill et al.'s signature features with LightGBM | 0.1552 | 4.92 | 84.7% |
| | The same without ICU-stay time | 0.1173 | 4.60 | 85.5% |
| | Also without measurement counts and missingness: our screener | 0.1053 | 4.84 | 83.8% |
| 5 | GRPO veto behind our screener, clinical reward only | 0.1275 | 1.92 | 74.9% |
| 6 | Plus two White Circle policies: `wc-r1` | 0.1348 | 2.27 | 75.6% |
| 7 | Plus a third policy on shock and organ dysfunction: `grpo-wc3-live-r1`, submitted | 0.1309 | 3.67 | 82.2% |

- **LLM alone:** predicting on its own, gpt-oss lost to XGBoost. Fine-tuning made it alarm more, and utility fell below zero. So we stopped asking the LLM to predict and let it only veto a screener's alarms. Behind XGBoost, the veto came within 0.004 of XGBoost's utility with 27% fewer false alarms.
- **Screener:** the 2019 winner's design doubled XGBoost's utility, but part of that came from ICU-stay time and from how often values were recorded, which can follow a hospital's routines as much as the patient. We removed those inputs and took the lower score, 0.1053.
- **Veto training:** the veto beat its screener once training kept gpt-oss's attention sinks live, as Method explains. The clinical reward alone cut false alarms by 60%, but fewer septic patients were alerted by onset + 3 h: 74.9% against 83.8%.
- **White Circle policies:** two policies in the reward gave the highest utility on this sample, with the same drop in alerted patients. The third policy, against vetoes that ignore shock or severe organ dysfunction, brought alerted patients back to 82.2% with 24% fewer false alarms than the screener. We submitted that model.

Sources under `competition/results/`: [`m-official/m.json`](competition/results/m-official/m.json), [`m-official/m-signature-clean.json`](competition/results/m-official/m-signature-clean.json) and [`port-veto/score-wc3-live.json`](competition/results/port-veto/score-wc3-live.json).

## Method

- **Base model:** `unsloth/gpt-oss-20b-BF16`, the BF16 release of `openai/gpt-oss-20b`, with LoRA rank 32 on the attention projections.
- **Data:** the PhysioNet/CinC 2019 Challenge ICU data: 40,336 stays, CC BY 4.0. Training uses Hospital A only. Hospital B is held out for evaluation, and the tests check that no patient crosses over. SFT data: 53,091 hourly alarm rows from 8,469 Hospital A patients.
- **Design:** two stages, in the spirit of [COMPOSER](https://doi.org/10.1038/s41746-021-00504-6) (Shashikumar et al., 2021), which adds a conformal step that labels unfamiliar inputs "indeterminate" instead of alarming. Our second stage is an LLM. A LightGBM screener built on the 2019 winner's signature features raises hourly alarms. We removed ICU-stay time, measurement counts and missingness splits from it so it can't lean on stay length or on how often values were recorded. The LLM reads the chart at each alarm and returns keep or veto with a one-line reason that cites a chart value. It can remove alarms but never add one.
- **Training:** Halo 1.3.0 LoRA SFT for 350 steps, then offline DAPO GRPO on 683 scored groups, on 1× B200. We kept gpt-oss's attention sinks live (`reset_sinks: false`, FlashAttention 4): Halo's default reset collapsed the model's general skills in vLLM.
- **Reward:** a clinical timing reward ([`reward.py`](competition/sepsis/reward.py)) combined with White Circle Policy API scores on three [policies](competition/sepsis/whitecircle_policies.json): the reason cites a real chart value, the reason agrees with the decision, and a veto doesn't ignore shock or severe organ dysfunction.
- **Halo tracks entered:** post-training `ft-gpt-oss`, plus the best-use tracks for Modal, White Circle, Nebius Token Factory, OpenRouter, Firecrawl and Lovable. What ran where and what it cost is in the writeup's "Platforms used" section.

## Reproduce

From the repository root. Full guide with pinned images, revisions and hashes: [`competition/reproduction/README.md`](competition/reproduction/README.md).

Audit the recorded results. CPU and the Python 3.11 standard library, a few seconds:

```bash
python3 competition/sepsis/reproduce.py recorded --out /tmp/sepsis-recorded
```

Recompute the screener's scores on all three draws. CPU and NumPy, a few minutes, and the scores must match exactly:

```bash
python3 competition/sepsis/reproduce.py screener --out /tmp/sepsis-screener
```

The judges' command for seed 0, base and trained. 1× H100 in the Halo vLLM image, about 23 minutes with cached weights:

```bash
python3 competition/sepsis/judge_eval.py --model unsloth/gpt-oss-20b-BF16 --seed 0 --out /tmp/sepsis-eval-base
python3 competition/sepsis/judge_eval.py --model lucy143/gpt-oss-20b-sepsis-veto --seed 0 --out /tmp/sepsis-eval-trained
```

All three seeds in the pinned image. x86-64 Linux, Docker with the NVIDIA Container Toolkit and about 100 GB of free disk; about 75 minutes on 1× H100 plus downloads:

```bash
bash competition/reproduction/run_gpu.sh /scratch/sepsis-three-seed
```

Retraining replays GRPO from the released SFT adapter and scored groups: `bash competition/sepsis/train_halo_local.sh` on 1× B200 in `halo:blackwell-1.3.0`. The GRPO stage took about 25 minutes.

## Limitations

- Retrospective evaluation on one public dataset. Hospital B was held out of training but also informed checkpoint selection. No prospective or clinical study.
- Alerts per shift are estimated from hourly alarms. We did not observe workload.
- Utility varies a lot between draws. Seed 2 is much lower for every system, so the 3-seed SD is large next to the gain.
- In a simulated flu-season ward with 10.8% septic patients, utility fell from 0.2932 for the screener alone to 0.2747.
- General skills on a 200-item check: 93.0% for the trained model and 92.5% for the base model, each with its default chat template. The first template I published forced an empty reasoning channel and held arithmetic down; the base model's template restores it with no retraining.
- The paired replay and the six ward stress tests resample Hospital B stays. The eICU demo check covered data availability only.

## Future work

- **Staggered-treatment escalation score.** Replace keep/veto with an escalation level that maps to the steps of care (tests → fluids → antibiotics), so a borderline chart can trigger a lab draw without a full sepsis alert.
- Evaluate on a second hospital system with verified sepsis-onset labels.
- Recover the arithmetic regression, and adapt the veto threshold to a ward's sepsis rate.

## Links

- Research: https://lucylu.org/research/
- Background essay: [Sepsis: The Leading Killer Missing From the Lists](https://lucylu.org/writing/sepsis-the-missing-killer/)

This repository is a fork of [whitecircle/halo](https://github.com/whitecircle/halo). The competition's own instructions are in its [`competition` branch README](https://github.com/whitecircle/halo/blob/competition/README.md). Halo itself is documented in [`human-docs/`](human-docs/) and [`agent-docs/`](agent-docs/).
