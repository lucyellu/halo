# Blinded audit of base and trained explanations

We sampled 24 alarm hours from the saved PhysioNet 2019 Hospital B replay, one per stay, balanced by the trained veto's decision at the 0.50 threshold. Both judges saw the same chart measurements and two anonymized replies in randomized order. They scored whether measurement claims were supported, whether the reason matched the decision, and whether a hold addressed concerning chart values under the project rubric. The judges did not see cohort outcomes. This stratified pilot measures judge behavior on these cases. The official clinical utility uses the benchmark's outcome-based scorer. [PhysioNet dataset, CC BY 4.0](https://physionet.org/content/challenge-2019/1.0.0/) · [Audit code](../sepsis/partner_audit.py)

We used the three saved Firecrawl extracts to design four synthetic control pairs. The Sepsis-3 criteria informed the hypotension and lactate example. The Surviving Sepsis Campaign's discussion of lactate and clinical context informed the fabricated measurement example. The PhysioNet challenge paper's hourly prediction and timing-based penalty informed the contradictory decision and future-evidence examples. The control labels encode our audit rubric. [Source links and control labels](source-challenge.json)

| Judge | Valid responses | Exact synthetic control verdicts | Grounded, base to trained | Consistent, base to trained | Addresses concern, base to trained |
|---|---:|---:|---:|---:|---:|
| Nebius Nemotron 3.5 Lightning | 28/28 | 1/8 | 1/22 → 8/22 | 6/22 → 9/22 | 5/22 → 9/22 |
| OpenRouter Gemma 4 26B A4B | 26/28 | 6/8 | 13/22 → 17/22 | 20/22 → 17/22 | 22/22 → 20/22 |

The denominator of 22 includes only Hospital B pairs with valid verdicts from both judges. Exact control scoring requires all three flags to match the expected flags for a reply. Across the 44 matched replies, the judges agreed on grounding for 19, consistency for 18, and whether the explanation addressed concerning values for 14. They assigned more grounding passes to the trained model, while consistency moved in opposite directions. The large disagreements and small control set limit what these judge scores can establish. Both models are identified in the results alongside their per-case verdicts, prompt hashes and routing metadata. [Recorded results](partner-audit-results.json)

## Rerun the pilot

The CLI uses the [frozen inputs](partner-audit-inputs.json) from the reported run and previews the sample and hashes by default. Set the provider API keys in the environment or use `--keys-dir` with the established local key directory. Supply fresh output paths.

```bash
python3 competition/sepsis/partner_audit.py --judge nemotron-3.5-lightning --out /tmp/nebius-audit.jsonl --run
python3 competition/sepsis/partner_audit.py --judge gemma-4-26b-a4b --out /tmp/openrouter-audit.jsonl --run
```

The Dec 9 run used 28 calls per provider. Usage-based cost was about $0.0032 for Nebius and $0.0044 for OpenRouter. The source controls reused the three earlier scrapes.

To confirm the original sample, pass `--archive data/port-veto`. This reads the local `b-veto-prompts.jsonl` and the `b-veto.jsonl` outputs in `eval-base/` and `eval-grpo-wc3-live-r1/` under that directory. The seed is 20261209.
