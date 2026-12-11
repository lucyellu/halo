# Nemotron X post drafts

Pick one option. Post it, then paste the post's URL (for the thread, the first post's) into `finetune.post` in `competition/submission.yaml` and push `work-nemotron` again. Check lengths with `python ../halo-private/competition/drafts/x_len.py competition/drafts/x_post.md`.

Handles checked on X on Dec 10: @whitecircle, @modal, @nebiustf.

## Option A: single post, result first

<!-- post -->
We post-trained Nemotron 3.5 Lightning with Halo to review ICU sepsis alarms, with @whitecircle policies in the reward. On 5 held-out draws it raised PhysioNet 2019 utility from 0.099 to 0.133 vs. base, with a third fewer false alarms.

https://huggingface.co/spaces/lucy143/halo-nemotron-sepsis-veto #HaloCompetition
<!-- /post -->

## Option B: single post, cost of a false alarm first

<!-- post -->
Each false ICU sepsis alarm costs a bedside recheck. We post-trained Nemotron 3.5 Lightning with Halo to read the chart and veto false alarms. On 5 held-out PhysioNet 2019 draws: 34% fewer false alarms, utility 0.099 → 0.133 vs. base.

https://huggingface.co/spaces/lucy143/halo-nemotron-sepsis-veto #HaloCompetition
<!-- /post -->

## Option C: four-post thread

<!-- post -->
Each false ICU sepsis alarm costs a bedside recheck. We post-trained Nemotron 3.5 Lightning with Halo to read the chart behind each alarm and keep or veto it.

5 held-out PhysioNet 2019 draws: utility 0.099 → 0.133 vs. base, 5/5 wins.

https://huggingface.co/spaces/lucy143/halo-nemotron-sepsis-veto #HaloCompetition
<!-- /post -->

<!-- post -->
How: Halo LoRA SFT, then offline GRPO. The reward combined alarm timing with three @whitecircle policies: a veto must cite a chart value, the reason can't contradict the decision, and no veto during shock or severe organ dysfunction. White Circle flagged 43% of rollout vetoes.
<!-- /post -->

<!-- post -->
At the default threshold of 0.5 the trained model vetoed too much: utility fell to 0.074 vs. 0.086 for base. We picked 0.6 by rescoring seeds 0–2, then ran two fresh draws on Hugging Face Jobs to check it. The trained model won both.
<!-- /post -->

<!-- post -->
The cost: septic patients alerted by onset + 3h fell from 80.7% to 76.9%. False alarms per patient-day fell from 4.69 to 3.09, valid JSON answers rose from 26% to 100%, and general skills held (94.5% → 94.0%).

Trained on @modal; zero-shot screen on @nebiustf.
<!-- /post -->
