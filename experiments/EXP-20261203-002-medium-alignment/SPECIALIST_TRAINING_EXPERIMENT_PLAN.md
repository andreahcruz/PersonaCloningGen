# Specialist training plan

Fresh LoRA adapters start from the pinned base `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. They do not start from pass 2 or step 735.

Configuration shared by the launched runs: rank 16, alpha 32, dropout 0, targets q/k/v/o/gate/up/down, AdamW weight decay 0.01, gradient clip 0.3, sequence limit 2048, accumulation 4, learning rate 2e-5 cosine to 2e-6, warmup 3 percent of steps. Loss is the sum of supervised-token cross-entropy divided by the supervised-token count in the accumulation group. That is the coverage and interleaved normalization.

X-only rows: 8640 after removing 1,034 coverage rows whose exact prompt string was one of the DEC-049 requests. The removed prompts are shared taxonomy lines such as "about: AI adoption," not only the thirty individual posts. Long-form rows: 2570. LinkedIn-only rows available and not launched: 484. Social-only rows available and not launched: 9124.

The context-free arm trains the long-form rows with the user message only. The context-aware arm trains the same ids, the same outputs, and the same order. Its messages are `render(optional_medium_payload(...))`, and inference for that arm uses the same call. Required-fact targets are not in this pair. The pre-launch counts are in `PLANNED_TRAINING_RUNS.md`.

Historical interleaved throughput was 2.12 seconds per step and 2.14 hours for 3,632 steps. The X run is one pass, so its step count is ceil(rows/4). The two context arms are shorter.

Development panel: 21 holdout prompts. They are not independent. The protected reserve has 346 URLs and was not opened.

Earlier blog-only results stay in EXP-20261116-001, EXP-20261117-006, EXP-20261118-001, and EXP-20261118-002. Those runs are not a fresh specialist from the pinned base on the current joint curriculum, so they do not answer this comparison by themselves.

No adapter is installed.
