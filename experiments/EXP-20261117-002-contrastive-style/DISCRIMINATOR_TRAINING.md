# Discriminator

No discriminator was trained.

`config/train_discriminator.py` applied the gate in `config/gates.json` and wrote `metrics/train_gate.json`. The gate requires 60 suitable pairs, 12 suitable development pairs, and 8 suitable training pairs in each format. The run has 15, 4, and a training split of 4 blogs, 7 X posts, and no LinkedIn posts. Median length and opening variety would have passed. The count floors did not.

The logistic regression described in the design was not fit. No second rewriter was run. Checkpoint-250 drafts were not reranked. Neither Llama generator was loaded for this study.
