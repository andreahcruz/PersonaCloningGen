# Staged schedule

Question: does article-first training, then a one-step rotation of the same 4,000 rows, improve task adherence without giving back checkpoint 250's article length?

Held fixed: the EXP-20261111-010 execution rows and targets, token-mean loss, rank-16 QLoRA, 250-step cosine with 8 warmup steps, and the frozen EXP-20261112-001 suite. Trainer seed 42. The execution-file order already comes from the preparation seed 298. Retrieval stays off. Checkpoint 250 is not loaded.

The difference from checkpoint 250 is order and format-pure windows. It is not a pure shuffle, and it is not Alternative B.
