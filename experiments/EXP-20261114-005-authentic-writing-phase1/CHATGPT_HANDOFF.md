# Phase 1 review handoff

Date: 2026-11-15. Directory: `experiments/EXP-20261114-005-authentic-writing-phase1`. No adapter was trained. Checkpoint 250 is unchanged, SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. `october-2026.v1` was not changed. `generate.py` was not changed.

## Length and ceilings

Eligible documents, one source row each. Body tokens exclude the prompt and the end-of-turn token.

| Format | Documents | Median words | P25–P75 words | Median body tokens | Default ceiling | Extended ceiling |
|---|---:|---:|---|---:|---:|---:|
| Blog | 3,466 | 526 | 325–865 | 718 | 2,008 (90%) | 2,646 (95%) |
| LinkedIn | 809 | 118 | 69–219 | 161 | 551 (90%) | 675 (95%) |
| X | 19,960 | 22 | 17–34 | 40 | 91 (95%) | 220 (99%) |

Every eligible blog, LinkedIn post, and X post fits in 16,384 with its instruction, the Llama 3.1 template, and the end-of-turn token. Do not raise the training context. Frozen panel budgets stay 768 / 320 / 160.

## Prompt pilot

36 generations, not 108. The contract named 12 topics per format and also 36 items. This review needed all three formats inside that size, on development prompts, not the 30-topic benchmark. The run is 4 validation blog titles and 4 already-audited X and LinkedIn topics, each under the training line, the “complete” line, and the existing format profile. Seed 42, retrieval off, ceilings 2,008 / 551 / 91. Details are in `PROMPT_PILOT_FINDINGS.md`.

“Complete” did not pin blogs to one length. All eight training and contract blogs stopped on their own, between 137 and 1,010 words. The format profile did the opposite: three of four blogs hit 2,008 tokens and all four were 1,388–1,579 words. X did not become a 22-word post under any arm. Zero of twelve X drafts fell in the 17–34 word band. Medians were 72, 75, and 74 words, and the format-profile arm hit the 91-token ceiling on all four. Two of those started `Post 1/5` and were cut off. `x_thread` asks for 40–560 words and 3–7 posts. That is not the training target, and it does not fit the single-post ceiling. LinkedIn still runs long. The contract median was 241 words, just above the authentic 75th percentile, and one draft still hit 551 tokens.

The October X length gate is 3–280 words, so these mini-posts pass it. That gate was not changed. Prompt wording does not undo the short-form length the adapter learned. Keep the one-line contract for blogs. Do not put the format profile or a word quota into training.

## Next training run

Neither complete-document design isolates auxiliary-task removal. Counts are in `metrics/exposure_designs.json`.

| | Checkpoint 250 | A, runnable | B, 4,000 visits |
|---|---:|---:|---:|
| Visits | 4,000 | 2,624 | 4,000 |
| Steps | 250 | 164 | 250 |
| Unique documents | 2,630 | 2,624 | 2,630 |
| Repeated documents | 822 twice, 274 three times | 0 | 1,370 articles twice |
| Supervised tokens | 2,986,457 | 2,190,077 | 3,943,726 |
| Blog tokens | 2,877,868 including openings and continuations | 2,081,573 | 3,835,137 |

A is one pass over the 1,630 complete articles and the same social rows, dropping the six shortest X posts (85 tokens) so 16 divides the visits. B keeps 250 steps and adds 1,753,564 tokens of second views of those articles. The cosine horizon matches checkpoint 250 only for B. At the measured 712 supervised tokens per second from steps 101–250, A is about 51 minutes and B about 92 minutes. Peak GPU in that segment was 15,623 MiB. Memory does not require a longer context.

Run A next, and do not read a gain or a loss as “the auxiliary tasks were the cause.” Replace checkpoint 250 only if style and perspective move closer and the paired interval excludes zero in that direction, with task adherence, writing quality, completion, and copying still inside the existing guardrails. An interval that contains zero is not equivalence. Checkpoint 250 stays in that case. B is not the next run: a gain would be confounded with a second pass over the long articles.

Score with `october-2026.v1`. Keep the fixed-length style diagnostic for matched comparisons. Do not add a style metric. Report completion at the frozen budgets and, separately, at 2,008 / 551 / 91.

## Labels

v2 rerun of the same 200: `SOCIAL_LABEL_PILOT_RERUN.jsonl`, SHA-256 `904fc0aa271a7fc0e8eef2840cbfa4ca7ca72db089cc6aa7d446a058889dd17b`. Angles under 40 words are gone. Nine of ten X link pointers now abstain. Five of thirteen LinkedIn promotions now abstain. The five clear short X posts are still dropped. `linkedin-017` still reverses the commercial-role claim. Usable topics remain about 54 X, after swapping one missed link for the repaired WP Engine topic and dropping leaking angles, and 81 LinkedIn.

Fresh sample, rules frozen, seed 299, 200 new training ids: `SOCIAL_LABEL_VALIDATION.jsonl`, SHA-256 `7e9414a7be0a511f3cda0ed8a6883fd9ba56772d71f40ede164be740e07aee25`. About 38 of 100 X topics and 86 of 100 LinkedIn topics are usable. The model still labels long event schedules and job ads. No invented companies showed up. Do not bulk-label, and do not train on an instruction that still appends an angle.

## Preference learning

Not started. It waits on a supervised adapter that has already been scored, with the style guardrail held and an accepted social-label subset that does not use validation or test families.
