# Audit handoff

Date: 2026-11-15. Directory: `experiments/EXP-20261115-002-style-eligibility-audit`. Read-only against cleaned sources, the checkpoint 250 execution file, the Design A execution file, and the phase-1 label files. No dataset, labeler, evaluator, or demo change. No new training run.

Checkpoint 250 remains the retained adapter: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. `october-2026.v1` was not changed.

## Design A

Training in `experiments/EXP-20261115-001-complete-document-sft` is `PASS` at global step 164. Supervised tokens: 2,190,077. Final adapter SHA-256: `ec35083a4b7acdcebaeb23772641049ad8ae66a3e892c7175f9bf78c01d75699`, verified by reload at the step-164 eval loss 2.7323246002197266. `metrics/progress.json` still says `RUNNING`; `metrics/completion.json` and `metrics/training.json` are the terminal record. Do not restart the 164 steps.

Fifteen unscored `design_a` rows are in `raw/frozen_generations.jsonl` at the October frozen budget. There is no judge output. Do not start a GPU evaluation until it is authorized. Do not replace checkpoint 250 on validation loss. The written rule still requires style to move closer with an interval that excludes zero, and the guardrails to hold. Perspective sits with style. Exact length matching is not the objective. Keep the fixed-length style diagnostic and the format length and completion numbers as diagnostics.

## What the source audit found

Thirty blogs were auxiliary-only in checkpoint 250. All 30 complete articles exist in `data/cleaned/jasonlemkin_blog.jsonl` and are complete-article rows in Design A. See `AUXILIARY_ONLY_BLOG_EXAMPLES.md`.

X posts under 12 words: 4,317. LinkedIn posts under 50 words: 1,197. They were dropped before labeling and have no split assignment. The floors are not quality judgments. Short finished posts, especially LinkedIn posts of 20–49 words, are useful style supervision. Link pointers, teasers, and ads are not. See `SHORT_X_EXAMPLES.md` and `SHORT_LINKEDIN_EXAMPLES.md`.

The v2 labeler still abstains on `x-010`, `x-050`, `x-075`, `x-080`, `x-091`, and `fresh-x-015`. `linkedin-017` still reverses the commercial-role claim. Long event listings are still labeled. See `TOPIC_LABEL_FAILURE_EXAMPLES.md` and `STYLE_VS_TOPIC_TRAINING_ELIGIBILITY.md`.

Do not bulk-label. Do not train on an instruction that appends an angle. A later label pass should record style acceptance and topic acceptance separately, and should not treat a missing topic as a reason to discard authentic prose.
