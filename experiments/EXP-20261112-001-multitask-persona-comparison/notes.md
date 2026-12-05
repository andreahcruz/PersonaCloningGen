# EXP-20261112-001 multitask persona comparison

Question: does the 250-step multi-task adapter write more like Jason Lemkin than the base model and the historical relabel adapter, on a frozen 24-prompt test-family suite?

Held fixed: October persona metrics, historical decoding (temperature 0.7, top_p 0.9, repetition penalty 1.15, seed 42), one sample per cell, retrieval off, and the checkpoint-250 and relabel adapter files.

The base model is not claimed to be independent of pretraining text. Prompts use test-family titles only. Bodies are not shown to the models.

Writing-quality scores stay unavailable unless the historical real/normal/degraded gate and the defensive-transport injection check both pass.
