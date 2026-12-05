# Interleaved coverage

Question: does training the same 14,525 DEC-044 rows in a coverage-aware interleaved order preserve blog and social writing better than the pool-exhaustion schedule?

Held fixed: joint step 120, row membership, one visit, 3,490,389 supervised tokens, LoRA r=16 alpha=32 dropout 0, AdamW, token-mean loss, batch 4, sequence 2048, cosine 2e-5 to 2e-6, clip 0.3, weight decay 0.01.

Changed: visit order only. The order is `experiments/EXP-20261202-001-writing-convergence/audit/PROPOSED_INTERLEAVED_ORDER.csv`. Batching is still four separate forwards. There is no new packing confound.

Pass 2, step 120, the coverage checkpoints, and DPO step 579 are read-only. This run does not call `train_coverage.py`.

A second epoch, if run, starts from this run's final checkpoint with a fresh AdamW and a 5e-6 peak. It is a separate exposure question.

The completion scorer in the repository is `completion-assessment.v2`. v1 was overwritten. v2 is the scorer that does not apply the old X punctuation rejection.
