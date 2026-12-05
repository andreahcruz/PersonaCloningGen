# Notes

Question: which medium-specific prompts, context budgets, and pipeline components improve blog, X, and LinkedIn generation from multitask DPO pass 2?

Held fixed: the pass-2 adapter and its weights, the closeout tokenization path, temperature 0.7, top-p 0.9, repetition penalty 1.15, natural EOS, and the three development titles. The 64-title panel and the 376 reserved families were not read. October social validation and test text was counted and not loaded.

What ran: a census of train-owned lengths, a real prefill-and-decode capacity ladder, validation-proxy calibration, retrieval into a query copy of the LightRAG snapshot, 98 new drafts, and four reused closeout drafts. Three blog combination rows reuse the task-note ablation instead of generating the same draft again.

Result: the reliable total sequence is 4,096 tokens. A 6,144-token prefill completed and was rejected for latency and allocator reservation above the card. Decoding stays at the existing setting. Fine-tuning alone remains the default. Context combinations did not clear the predefined margin once they were paired. Context-conditioned training was not run and is not justified by this panel.

Failures: topic-conditioned X posts usually hit the 256-token ceiling. Blog full stacks dropped retrieval to fit the 768-token prompt budget, and one of them shared an 8-word span with the retained context. No memory abort and no weight update.
