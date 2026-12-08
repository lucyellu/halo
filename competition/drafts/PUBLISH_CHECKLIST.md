# Nemotron release checklist

Private draft for `ft-nemotron` on `work-nemotron`. The three base Nemotron results and general-skills baseline are in `competition/results/nemotron/`.

1. Finish scoring the Hospital A rollout groups and training the Nemotron GRPO checkpoint.
2. Compare the trained checkpoint with base Nemotron on the same three Hospital B draws and general-skills check. Record any regressions.
3. If the trained checkpoint improves the competition task, stage its weights, the selected SFT adapter, and the Nemotron-specific scored groups. Verify the standalone replay uses those files.
4. Update the manifest, competition summary, and Nemotron Space with the measured results and accurate platform usage.
5. With publication approval, make the required artifacts public, verify the evaluation anonymously, and complete the competition submission fields.
