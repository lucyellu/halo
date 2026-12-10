# Nemotron release checklist

Branch `work-nemotron`, track `ft-nemotron`, pushed to the public fork `lucyellu/halo` as its own branch. The gpt-oss entry stays on `work`.

- [x] Model public: https://huggingface.co/lucy143/nemotron-3.5-lightning-sepsis-veto (merged GRPO checkpoint, NVIDIA notices and OpenMDW license copied from the base release)
- [x] Training data public: https://huggingface.co/datasets/lucy143/halo-nemotron-sepsis-veto-training (SFT adapter, scored groups, trajectories)
- [x] Writeup public: https://huggingface.co/spaces/lucy143/halo-nemotron-sepsis-veto
- [x] Five Hospital B draws at `--tau 0.6`, per-draw summaries in `competition/results/nemotron/`
- [x] `final_review: true`
- [ ] Post on X from `drafts/x_post.md`, put the URL in `finetune.post`, push `work-nemotron` to `public` again before Dec 13, 11:59 PM PT
