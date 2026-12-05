# Multi-format validation

The suite was frozen before generation. It has 16 development blogs (8 Dear SaaStr and 8 conventional titles already used in EXP-20261118-001), 16 held-out LinkedIn posts, and 16 held-out X posts. Families are disjoint from the 4,000 training visits. The unused blog test sample was not generated. Retrieval was off. Decoding was temperature 0.7, top-p 0.9, repetition penalty 1.15. Budgets were 2,008, 551, and 160 new tokens.

Checkpoint-250 blog drafts were copied from EXP-20261118-001 because the prompt, seed, and budget matched. Everything else was generated in this run. The comparison arm is the final seed-43 adapter `2ebfacc4cf1d9e679882db28b47b9f7223761b38f05bf3e70f16308d95f2a7fd`. No intermediate checkpoint was scored.

Differences below are seed 43 minus checkpoint 250. A positive style or perspective number means seed 43 is farther from the author reference. Intervals are paired 95% bootstrap intervals, seed 298.

| Medium | Style | Perspective | Fixed-length style | Words |
| --- | --- | --- | --- | --- |
| Blog | +0.065 [−0.044, 0.197] | +0.033 [−0.156, 0.234] | −0.044 [−0.157, 0.049] | −23 [−251, 211] |
| LinkedIn | −0.100 [−0.212, 0.008] | −0.176 [−0.399, 0.059] | 2 pairs, no interval | +94 [16, 174] |
| X | +0.082 [0.020, 0.144] | +0.120 [0.000, 0.234] | no draft reached 200 words | −16 [−37, 3] |
| Pooled | +0.015 [−0.046, 0.079] | −0.008 [−0.119, 0.108] | −0.021 [−0.121, 0.064] | +18 [−67, 97] |

Blog natural-stop counts were 14 and 15 of 16. Sentence-final endings were 9 and 6. Citation artifacts were 2 and 2. Source 8-gram overlap appeared in 3 and 4 drafts.

LinkedIn natural stops were 15 and 11. Citation artifacts were 2 and 1. No LinkedIn draft copied an 8-gram from its held-out source. Seed 43 wrote longer posts: 233 words against 139. That length gap is the one LinkedIn interval that excludes zero.

X natural stops were 13 and 16. Citation artifacts were 5 and 4. No X draft copied an 8-gram from its held-out source. The style distance was empty on the first scoring pass because the X file stores the body in `text`, not `content`. The table uses the corrected rescore. Fixed-length style does not apply at this length.

The LinkedIn and X instructions in the executed data are generic: "a SaaS founder takeaway" and "a sharp SaaS observation". The 16 rows are different generation seeds and different held-out sources for the copying check. They are not 16 distinct topics. Topic coverage is not interpretable there. The X and LinkedIn intervals also treat those seeds as independent, which the shared instruction violates, so those intervals are narrower than a topic-level interval would be.

Pooled citation difference is −0.042 [−0.188, 0.104]. Pooled format-rule difference is −0.042 [−0.146, 0.063]. The X format rule, a single block of at most 80 words, passed for only 3 and 5 drafts. Both models often write past a single-post shape under the 160-token ceiling.

Six excerpts, two per format, were read blind by local `qwen2.5:14b` after the scores were already computed. The prompts were fixed by file position. The judge picked seed 43 three times and checkpoint 250 three times. That split is a reading check, not a selection result. The model was unloaded afterward.
