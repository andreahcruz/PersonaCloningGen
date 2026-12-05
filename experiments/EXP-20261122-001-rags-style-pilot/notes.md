# Question

Does Wegmann centroid retrieval or BM25, at one train-owned excerpt, move checkpoint 250 closer to the October style profile than the same model with retrieval off?

# Held fixed

Checkpoint 250, the 12 validation titles, seed 260, the one-line prompt, and the October scorers. The no-retrieval drafts are copied from EXP-20261121-007. The frozen test was not read.

# Result

Neither arm was promoted. The centroid rank is one document for every title, which is what the one-author formula does. BM25 returned different documents and lowered topic coverage.

# Failures

Flan-T5 training was not run. Three BM25 drafts and one centroid draft stopped at 2008 tokens.
