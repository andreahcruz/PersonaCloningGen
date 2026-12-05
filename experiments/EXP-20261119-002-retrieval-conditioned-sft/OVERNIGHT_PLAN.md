# Overnight plan

Experiment `EXP-20261119-002-retrieval-conditioned-sft`. Clock starts at task receipt. Checkpoint 250 is read-only. No adapter is promoted. The final 16+16 blog test is not opened.

## Phase 1 gate, fixed before the counts

The earlier proposal retrieved passages only when they share no 8-word sequence with the target, then masked target tokens inside any 12-word sequence shared with those passages. The audit uses one word definition, `[A-Za-z0-9']+` lowercased, and the pinned Llama tokenizer for the supervised-token count. If the masked-token share of the supervised target is under 1%, that intervention is rejected and is not trained.

## Phase 2 contrast, if retrieval is usable

Arm A and Arm B both start from checkpoint 250, same 960 visits, same order, same seed 250, same AdamW 8-bit, weight decay 0.01, cosine schedule, warmup ratio 0.03, learning rate 1e-5, clip 0.3, microbatch 1, accumulation 16, 60 steps, no packing, assistant-only labels. Arm A’s prompt is the title plus one factual-restraint sentence. Arm B adds the same frozen notes. No target tokens are masked.

Common instruction, both arms:

`Write a blog post in the style of Jason Lemkin about: {title}`

`Use only facts you are sure of. Do not invent numbers, names, links, or personal events.`

## Groundability gate, fixed before the counts

Among training visits whose authentic article contains at least one money string or percentage, the share that has at least one of those strings also present in the four notes must be at least 0.25. Below that, the notes do not carry the target’s concrete figures often enough to test grounded reconstruction, and the two training arms are not launched. The inference fallback in the task statement replaces them.

## Evaluation, frozen before generations

Development 24 and confirmation 48, validation-owned, disjoint from train families, the final test, and the EXP-20261119-001 screen and confirmation ids. Decoding: temperature 0.7, top-p 0.9, repetition penalty 1.15, 2008 new tokens, one seed per topic. Primary comparison is Arm B versus Arm A under P2. A style-distance movement smaller than 0.05, or an interval wider than that, is not a win. Step 60 is the primary checkpoint.
