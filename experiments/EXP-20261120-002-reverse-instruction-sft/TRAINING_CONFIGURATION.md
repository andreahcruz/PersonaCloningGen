# Training configuration

Both arms initialize from checkpoint 250, `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Arm B does not initialize from Arm A. The reference directory is read-only.

Frozen before the first optimizer step:

- 1,829 articles, same ids, same order, same targets.
- Effective batch 16 (microbatch 1, gradient accumulation 16).
- 115 optimizer steps, one pass, cosine schedule, warmup ratio 0.03.
- Snapshots at steps 29, 58, 86, and 115. Step 115 is the primary checkpoint.
- Seed 250. AdamW 8-bit. Learning rate 1e-5. Weight decay 0.01. Gradient clip 0.3.
- Rank-16 LoRA, alpha 32, NF4, BF16, the seven original targets, carried by the checkpoint-250 adapter. This run does not retarget the LoRA.
- Maximum length 16,384. No packing. No target truncation.
- Assistant-only labels come from `pilot_contract.canonical`. The trainer's `assistant_only_loss` flag stays false because the labels are already masked, which is the same contract as EXP-20261119-002.
- Host-RAM guard: do not start under 6 GiB free; stop after three logs under 1 GiB; release gradient-checkpoint buffers under 4 GiB. Resume restores the last arm checkpoint, not checkpoint 250.

The horizon is not to be changed after a validation score.
