# EXP-20261119-001 adapter × retrieval crossover

Question: on held-out validation topics, does checkpoint 250 still lead base, seed 43, and blog-only step 215 when the same train-only dense evidence is added, and when it is not?

Held fixed: decoding contract, topic ids, seeds, and the frozen evidence file. October `voice_distance.py` is not edited. The final 16+16 blog test is not opened. No training.

Warnings: title-trigram overlap at 0.60 is the near-duplicate control; full-body cosine against the training corpus was not rerun. Condition B adds a short “do not invent” sentence that condition A does not have. The style-excerpt prompt adds a different sentence and uses 320 words, while dense evidence is longer and topic-specific, so condition C is not an isolated causal contrast. Host RAM was tight at the start of the run. The name-span diagnostic is high recall and flags title-case headings. Copying means are tail-driven: medians are zero. No adapter was promoted. The final blog test was not generated.
