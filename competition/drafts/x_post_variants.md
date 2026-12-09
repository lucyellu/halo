# X post variants

The canonical single post stays in `x_post.md` (the hub checks that file). These are alternatives.
Every post is at most 280 characters as X counts them: a link counts as 23, and arrows, minus signs, bullets and emoji count as 2.
Check with `python competition/drafts/x_len.py competition/drafts/x_post_variants.md`.

Handles to confirm on X before posting: @whitecircle_ai (used in the current draft), @modal_labs, @nebiusai, @OpenRouterAI.
Whichever you post, paste the first post's URL into `finetune.post` in `competition/submission.yaml`.

Numbers come from the Space writeup (3 seeds, hospital B, wc3 checkpoint). Don't round them differently in replies.

## A. Single post: results first (current draft)

<!-- post -->
We trained gpt-oss-20b with Halo + 3 White Circle policies to veto ICU sepsis alarms. On an unseen hospital it cut false alarms 24%, and 97% of the alarms it silenced were false. Utility rose 0.087 → 0.113 over 3 seeds.

https://huggingface.co/spaces/lucy143/halo-sepsis-veto @whitecircle_ai #HaloCompetition
<!-- /post -->

## B. Single post: the alarm burden first, cost stated

<!-- post -->
ICU sepsis screens fire ~5 alerts a shift. Most false.

We trained gpt-oss-20b with Halo to veto false ones, citing the chart. At an unseen hospital: false alarms -24%, 97% of vetoes right. Cost: ~1 in 100 septic patients alerted late.

https://huggingface.co/spaces/lucy143/halo-sepsis-veto #HaloCompetition
<!-- /post -->

## C. Three-post thread

<!-- post -->
1/ Sepsis alarms in the ICU are mostly false, so care teams learn to tune them out.

We post-trained gpt-oss-20b with Halo to veto the false ones and name the chart value behind each call. On a hospital it never saw, false alarms fell 24%.

#HaloCompetition
<!-- /post -->

<!-- post -->
2/ A screener raises the alarm; the model keeps or holds it. 97% of the alarms it held were false, and utility rose 0.087 to 0.113 on 3 of 3 seeds.

@whitecircle_ai policy checks were part of the GRPO reward, so a vague or unsafe reason scored lower.
<!-- /post -->

<!-- post -->
3/ The cost, plainly: about 1 in 100 septic patients lost their on-time alert (80.4% to 79.4% alerted by onset + 3h). Research demo, not a medical device.

Writeup, model, data and code:
https://huggingface.co/spaces/lucy143/halo-sepsis-veto
<!-- /post -->

## D. Six-post thread

<!-- post -->
1/ A good ICU sepsis screener fires ~5 alerts per 2 beds a shift. Most are false, so alarms get ignored.

We taught gpt-oss-20b to veto the ones it can explain away, and to say which chart value it used. Here's what worked and what nearly didn't.

#HaloCompetition
<!-- /post -->

<!-- post -->
2/ On a hospital it never trained on, over 3 seeds:

- false alarms per patient-day: 4.70 to 3.60 (-24%)
- 97% of the alarms it silenced were false
- PhysioNet utility: 0.087 to 0.113, better on 3 of 3 seeds
- every reason quotes a number from the chart
<!-- /post -->

<!-- post -->
3/ Two traps first. A model can "predict" sepsis from how long a patient has been in the ICU, a shortcut that won't travel. We cut those features.

And gpt-oss alone as the alarm scored below zero at the new hospital. So the LLM vetoes; it doesn't detect.
<!-- /post -->

<!-- post -->
4/ We put @whitecircle_ai policy checks inside the GRPO reward.

With two policies the model vetoed too many alarms, and some septic patients slipped by (76% alerted on time). A third policy, on shock, brought that to 82% and cut White Circle flags from 32% to 22%.
<!-- /post -->

<!-- post -->
5/ The bug that nearly sank it: Halo's default reset of attention sinks silently broke gpt-oss. General skills fell from 0.895 to under 0.1.

Keeping the sinks and using FlashAttention 4 on a B200 fixed it. All training and evals ran on @modal_labs.
<!-- /post -->

<!-- post -->
6/ The cost, stated plainly: about 1 in 100 septic patients lost their alert by onset + 3h (80.4% to 79.4%). It's a research demo, not a medical device.

Writeup, model, training data and code:
https://huggingface.co/spaces/lucy143/halo-sepsis-veto
<!-- /post -->
