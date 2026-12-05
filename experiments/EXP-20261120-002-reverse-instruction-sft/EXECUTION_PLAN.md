# Execution plan

Hypothesis: the same authentic articles, supervised on the same tokens, produce closer title-only authorial drafts when the training user turn states topic, audience, a title-derived task, and a closed structure than when it states only the title.

This is not a retrieval experiment. No LightRAG, dense index, CharLoRA, DPO, or synthetic target is added.

Order:

1. Build and audit the two visit files. Done before training. See the instruction and leakage notes.
2. Train Arm A, then Arm B, each from checkpoint 250, for 115 steps.
3. Generate the title-only development set at 2,008 new tokens for checkpoint 250, Arm A, and Arm B.
4. Score with the existing October style and perspective functions, `fixed_length_distance` at 200 and 400 words, topic coverage, repetition, sentence-final, citation flags, and source 8-grams. The writing-quality judge is left unrun and reported unavailable.
5. Apply `MODEL_SELECTION.md`. Run confirmation only if a candidate passes.
6. Do not run guided generation. A held-out brief that states the article's argument cannot be built without reading the body, and a title-only brief would repeat the primary prompt.

Decoding, if generation starts: temperature 0.7, top_p 0.9, repetition penalty 1.15, 2,008 new tokens, retrieval off, one frozen seed per topic. The eight-hour budget started at 2026-11-20 02:14 local. Partial results will be labeled partial.
