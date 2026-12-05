# Held-out source audit

The candidate pool is the 434 recoverable blogs from EXP-20261117-007. They were screened against both executed training manifests:

- Checkpoint 250: `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl`
- All-blog adapter: `experiments/EXP-20261117-006-all-blog-sft/FROZEN_TRAINING_MANIFEST.jsonl`

The screen covered document ids, family ids, body hashes, every task label including openings and continuations, and 4,321 complete-article training bodies. A hashed word-trigram cosine of at least 0.78 was confirmed with exact trigram cosine. A confirmed cosine of at least 0.75 was quarantined. That cutoff is stricter than the historical 0.80 cross-split screen.

No recovered id, family, or body hash appears in either manifest. October gold topics, at word Jaccard 0.50 or higher, match none of the titles. One article is quarantined: `blog:1215`, "Dear SaaStr: What’s It Like to Have Your Company Acquired by One of the Tech Giants?", exact trigram cosine 0.796 against trained `blog:2858`. It is not in the generation sample.

433 blogs remain eligible: 383 Dear SaaStr and 50 conventional. None of the other 433 produced a hashed trigram hit at 0.78, so no second near-duplicate was confirmed. This is a fine-tuning holdout. It is not a test of text the base model never saw in pretraining.

The frozen sample is 40 Dear SaaStr and 40 conventional articles, 80 distinct families, spread across length quartiles by a hash of the id. The original title is the only prompt text. The other 353 eligible blogs stay out of this generation and out of training. Shortfall against the cap of 40 is zero in both strata. The sample file is `FROZEN_EVALUATION_SAMPLE.jsonl`.
