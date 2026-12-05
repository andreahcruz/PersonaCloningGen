# Dataset equivalence

`FROZEN_EXECUTION_TRAIN.jsonl` is the first 4,000 lines of the executed dataset, copied without rewriting the JSON. Every row has `split: train`. Re-tokenization produced 2,986,457 supervised tokens and zero mismatches against the stored `tokens` and `supervised_tokens` fields.

Example order and the 16-example accumulation windows are the file order. The trainer uses a sequential sampler. The 16 validation rows stay out of the training file.
