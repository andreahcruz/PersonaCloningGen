# Matched interleaved SFT

This is an order experiment. It uses the same 14,525 packed rows, one visit each, the same step-120 start, the same LoRA, the same token-mean loss, the same 2e-5 cosine schedule, the same batch of 4, and the same 2,048 limit. It does not add rows, drop rows, resample, or change the loss weight.

## Why the rerun is informative

The executed run already mixes media in the first half. The defect is what happens after the context pools drain. From step 1,817 the longest same-medium run is 128, and the last quarter has no long-form tokens. Token-weighted learning rates were 1.604e-5 for blogs and 9.37e-6 for X.

The proposed order is a deficit round-robin over twelve strata: persona blog, X, LinkedIn, opening, continuation, Dear SaaStr, Q&A, topic, dense, realization, guided, and style. Within a stratum the order is the SHA-256 of the stratum name and the row id. A source family used in the previous eight picks is skipped when another row in that stratum is available. The full order is `PROPOSED_INTERLEAVED_ORDER.csv` (14,525 unique ids).

On that order the longest same-medium run is 9. Each fifth of the run contains about 1,970–2,000 X rows and about 384–395 blog rows. Token-weighted learning rates fall between 1.036e-5 and 1.125e-5 for every medium except Q&A, which is 29 rows and lands at 1.253e-5. Blogs and X would see the same schedule.

A matched rerun can show whether the late short-only tail and the early context drain changed the checkpoints. It cannot show whether a second epoch would help. That is a separate plan.

## Execution constraints

- New experiment directory. Do not write into `raw/coverage/` and do not call `train_coverage.py train`. That command resumes the finished run.
- Start checkpoint: `experiments/EXP-20261201-006-targeted-joint/raw/joint/step_0120`.
- Read the proposed CSV. Do not rebuild the order with a new seed.
- Save checkpoints at steps 363, 908, 1,816, 2,724, and 3,632.
- Fresh AdamW. There is no optimizer state at step 120 to resume.
- Expected step time about 8,000 seconds, from the measured coverage run, plus model load.
- Development screen after the run, on the same four prompts, before any second epoch or DPO.
- Do not read the 376 reserved families, the 64-title panel, or the social reserves.
