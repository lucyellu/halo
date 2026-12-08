# Nemotron release checklist

Private experiment on `work-nemotron`. Both models completed the three held-out evaluations and the general-skills check. The results and pipeline report are in `competition/results/nemotron/`.

The trained checkpoint reduced false alarms, lowered utility from 0.0857 to 0.0743, and reduced the share of septic patients alerted by onset plus three hours from 80.0% to 51.6%. The manifest keeps `final_review: false`.

For a future candidate, any checkpoint release should include the selected SFT adapter, the exact scored groups, NVIDIA's applicable notices, and a copy of the OpenMDW 1.1 license.
