# Training exposure

Checkpoint 250 is the step-250 adapter from `EXP-20261111-010`, file hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. The expanded adapter is `EXP-20261116-003` `adapter/final`, hash `ebea03073c08af1ff691ff8f10f72da3187fa331e6b514f5727d181592ce7585`. Both are fresh rank-16 QLoRA on the pinned 4-bit Llama 3.1 8B Instruct model, AdamW 8-bit, cosine, peak learning rate 1e-4, microbatch 1, accumulation 16. Neither loaded the other adapter.

| | Checkpoint 250 plan | Expanded SFT |
|---|---|---|
| Optimizer steps | 250, one pass of the frozen plan | 155, one pass |
| Warmup | 8 steps | ratio 0.03, about 5 steps |
| Train rows | 4,000 | 2,465 |
| Blog rows | 3,009 from 1,630 documents | 1,637 from 1,572 families |
| LinkedIn rows | 300 documents | 277 documents |
| X rows | 700 documents | 551 documents |
| Supervised tokens | 2,986,457 | 2,234,485 |
| Blog token share | 96.4% | 93.7% |
| LinkedIn tokens | 76,477 | 76,134 |
| X tokens | 32,112 | 65,670 |

Checkpoint 250's blog rows repeat documents. The plan has 1,600 complete articles, 800 openings, and 600 continuations. The expanded run has one row per training document and no opening or continuation task.

Instructions:

- Checkpoint 250 blogs, openings, continuations, and all 300 LinkedIn rows name a specific topic. All 700 X rows use the generic line "a sharp SaaS observation."
- The expanded run uses one template for every row: "Write a {blog, LinkedIn, X} post in the style of Jason Lemkin about: {topic}." Every X and LinkedIn row is topic-specific. New social topics carry the disclosed automatic-label noise from `EXP-20261116-003`.

What this does not separate:

- LinkedIn token counts are almost the same. LinkedIn instructions were already topic-specific for checkpoint 250. A LinkedIn style change cannot be assigned to "adding synthetic topic labels" on that evidence.
- X is the medium whose instruction changed from generic to specific, and X style distance moved slightly closer, with an interval that includes zero.
- The runs also differ in step count, warmup length, cosine horizon, blog repetition, and the absence of opening and continuation tasks. Any of those can change how long a LinkedIn answer gets before EOS.
- The October prompts were the same one-line contract for both adapters. The output-length shift happened at inference from different weights, not from a different eval label.

The experiments do not isolate synthetic topic quality.
