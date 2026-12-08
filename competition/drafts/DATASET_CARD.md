---
license: cc-by-4.0
tags:
  - white-circle-halo-competition
  - sepsis
  - nemotron
---

# Hospital A sepsis alert veto data for Nemotron

White Circle Halo Competition (`ft-nemotron`) training data derives from Hospital A of the PhysioNet/CinC Challenge 2019 (Reyna et al., 2020, CC BY 4.0). Hospital B is reserved for evaluation.

The Nemotron supervised job uses the same balanced Hospital A train split and patient-disjoint validation split as the primary entry. Offline GRPO uses completions produced by the Nemotron SFT checkpoint. The replay script expects `nemotron/sft-adapter/` and `nemotron/wc3-scored-groups.jsonl` under the release dataset. Stage those artifacts after the run is validated.
