# Frozen training plan

Written before any optimizer step. The schedule in `config/schedule.json` is not changed after validation results.

- Training families: 1,775. Training documents: 1,829.
- Visits: 1,829 complete, 915 opening, 686 continuation. Total 3,430.
- Supervised tokens: complete 2,242,959, opening 258,835, continuation 638,613.
- Gradient accumulation: 16. Optimizer steps: 215. One pass, no duplicated padding toward 250.
- Peak learning rate 1e-4, cosine decay, warmup 7 steps.
- Checkpoints save every 25 steps. Evaluation snapshots are steps 50, 100, 150, 200, and 215.
- Longest tokenized sequence: 13,494.
- Manifest SHA-256: `83f55df4c82623a7ffe422fcbd68a35bc295d6fcf42101558f1ab4950776718a`.

The run is a fresh LoRA on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Rank 16, alpha 32, dropout 0, seven projections, NF4, BF16, maximum length 16,384, microbatch 1, AdamW 8-bit, assistant-only token-mean loss, no packing. Checkpoint 250 is not the initialization.

## Checkpoint selection rule

Primary scores are full-draft style distance and perspective distance on the 32 frozen validation prompts. Lower is closer to the author. A new checkpoint is eligible only when at least one of those paired means improves on checkpoint 250 by 0.05 or more, the other does not regress by more than 0.05, the bootstrap interval for the improved metric is not consistent with a regression above 0.02, and the guardrails hold. Guardrails fail if the distinctive 8-gram copy rate or the citation-artifact rate rises by more than 0.10, or the sentence-final rate falls by more than 0.15.

If several checkpoints are eligible, the earliest one within 0.02 of the best eligible score is selected. If none is eligible, checkpoint 250 stays. The test sample is not used to pick the checkpoint.
