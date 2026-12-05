# Three-epoch plan

Frozen before the first optimizer step of this run.

The question is whether up to three passes over the same 3,430 train-only visits improve authorial style and perspective, and where validation peaks. Epoch count and the longer cosine schedule change together. This run does not separate those two.

- Source manifest: the one-epoch visit file, hash `83f55df4c82623a7ffe422fcbd68a35bc295d6fcf42101558f1ab4950776718a`.
- Three deterministic shuffles, seeds 42, 43, and 44. Order hash is in `config/schedule.json`.
- 10,290 ordered visits. 644 optimizer steps. Warmup 20. Peak learning rate 1e-4. Cosine across all 644 steps.
- Fresh LoRA. The one-epoch adapter is not resumed, because its learning rate had already decayed.
- Generation screen at steps 100, 200, 215, 300, 400, 429, 500, 600, and 644. Step 215 is the first checkpoint that has seen every epoch-1 visit; it also includes the first 10 visits of epoch 2. Step 429 likewise finishes epoch 2 inside that update. Step 644 is the exact end of epoch 3.
- The screen is eight prompts already used in the one-epoch validation: Dear SaaStr 01, 05, 09, and 13, plus conventional 17, 21, 25, and 29. Checkpoint 250 and one-epoch step 215 generations for those prompts are reused.
- Validation cross-entropy uses 16 other validation articles, 150–450 words, absent from the 32-prompt suite. It is a diagnostic. Training loss is logged every step. A full validation-loss pass every 25 steps is not practical on this 16 GB card, so the loss diagnostic runs at the generation milestones.

## Early stop

Stop before the next segment when two consecutive screen milestones are each at least 0.05 worse than the best earlier milestone on both style and perspective, and validation loss is higher than it was at that best milestone. One noisy milestone does not stop the run. A higher sentence-final rate or a shorter draft does not count as improvement.

## Selection

After the trajectory, choose the screen milestone with the lowest mean of style and perspective. If another milestone is within 0.02, keep the earlier one. Confirm that choice on the existing 32-prompt validation suite against checkpoint 250 and one-epoch step 215. Prefer a new checkpoint over checkpoint 250 only when style or perspective improves by at least 0.05, the other does not regress by more than 0.05, the improved metric's interval is not above 0.02 at the top, and copy or citation rates do not rise by more than 0.10. The test sample is used only after that choice, and only if a new checkpoint is selected. The one-epoch test file was never generated, so it is still unused.
