---
license: cc-by-4.0
tags:
  - white-circle-halo-competition
  - sepsis
  - nemotron
---

# Hospital A sepsis alert veto data for Nemotron

White Circle Halo Competition (`ft-nemotron`) training data derives from Hospital A of the PhysioNet/CinC Challenge 2019 (Reyna et al., 2020, CC BY 4.0). Hospital B is reserved for evaluation.

The Nemotron supervised job used the same balanced Hospital A train split and patient-disjoint validation split as the primary entry. Offline GRPO used completions produced by the Nemotron SFT checkpoint. The adapter and scored groups are stored in the private Modal volume for this experiment.
