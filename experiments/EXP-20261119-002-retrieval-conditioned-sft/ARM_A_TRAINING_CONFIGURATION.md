# Arm A configuration

Instruction-only continuation from checkpoint 250. No retrieved notes in the prompt. No target masking.

- Weights: `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250`
- SHA-256: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`
- Visits: `FROZEN_TRAINING_VISITS.jsonl`, 960 rows, order frozen
- Instruction: title line plus the factual-restraint sentence in `OVERNIGHT_PLAN.md`
- Target: authentic article, assistant tokens only
- Optimizer: AdamW 8-bit, learning rate 1e-5, weight decay 0.01, cosine, warmup ratio 0.03, clip 0.3
- Batch: microbatch 1, accumulation 16, 60 steps, seed 250, no packing
- Sequence cap: 16384, refuse truncation
- Saves: steps 20, 40, and 60 under `snapshots/arm_a/`
- Output directory: `adapter/arm_a/`, not the checkpoint-250 folder
