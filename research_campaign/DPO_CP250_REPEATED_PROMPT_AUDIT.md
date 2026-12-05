# Repeated-prompt audit before the multitask freeze

Rejection generation finished, and this audit was rerun on all 4,000 rows before the freeze. Prompt, chosen, and rejected counts below are complete.

Whitespace-normalized text is the duplicate key. A near duplicate is a pair inside the same single shared prompt whose word 8-gram Jaccard is at least 0.8. That pairwise check is applied to X and LinkedIn because each task has one prompt. It is not a claim about blog articles, which have many prompts.

## Unique prompts and chosen responses

| Task | Rows | Unique prompts | Unique chosen texts | Unique prompt-chosen pairs |
| --- | ---: | ---: | ---: | ---: |
| Blog complete article | 1,600 | 1,583 | 1,598 | 1,599 |
| Blog continuation | 600 | 600 | 600 | 600 |
| Blog opening | 800 | 794 | 798 | 798 |
| X post | 700 | 1 | 693 | 693 |
| LinkedIn post | 300 | 1 | 299 | 299 |

The earlier raw instruction-hash count for complete articles was 1,584. The whitespace-normalized count is 1,583, so one article-prompt pair differs only by spacing. X uses one executed instruction for all 700 rows. LinkedIn uses one other executed instruction for all 300 rows. Seven X chosen texts and one LinkedIn chosen text repeat another chosen text in that task. Those rows stay. A repeated prompt is not a reason to drop the authentic response.

These 4,000 rows are 4,000 unique document ids. They are not 4,000 independent prompts, and the X and LinkedIn negatives will not be 1,000 independent prompt contexts. They are different authentic responses, and different seeded samples, under two shared instructions.

## Seeds and sampling

Every row gets seed `2984000 + position` in the executed training slice. A failed quality check retries at that seed plus 1,000,003. The seed does not depend on the prompt text. All 4,000 seeds are distinct, including the 700 X rows and the 300 LinkedIn rows. No shared prompt has two rows on the same seed.

Decoding is sampled: `do_sample` is true, temperature 0.7, top-p 0.9, repetition penalty 1.15. `torch.manual_seed` is set before each sample. This is not greedy decoding. A later GPU run is not claimed to reproduce the same tokens.

## Rejections

| Task | Rows | Unique rejected texts | Exact extra copies | 12-word prefix extras | Jaccard ≥ 0.8 rows | Token-cap rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete article | 1,600 | 1,599 | 1 | 3 | not computed | 0.149 |
| Continuation | 600 | 600 | 0 | 0 | not computed | 0.002 |
| Opening | 800 | 800 | 0 | 1 | not computed | 0.004 |
| X post | 700 | 700 | 0 | 57 | 0 | 0.813 |
| LinkedIn post | 300 | 300 | 0 | 124 | 0 | 0.003 |

Article stops are 1,219 end-of-turn, 238 token-cap, and 143 reused rows whose original stop reason was not stored. Continuations hit the cap once. Openings hit it 3 times. LinkedIn hit it once. X posts hit the 256-token cap on 569 of 700 samples. All 700 X strings are unique, and none reach 8-gram Jaccard 0.8, but 57 extra rows share a 12-word opening with another X rejection. LinkedIn has 124 such prefix extras and no Jaccard-0.8 pair. Those rows stay. They are distinct samples under one prompt, not 700 or 300 independent prompt contexts.

## Token length, truncation, and termination

Completion tokens are the chat-template answer span kept under the 5,137 training ceiling, including an end-of-turn token only when that token fits.

| Task | Chosen tokens min / median / p90 / max | Chosen truncated at 5,137 | Chosen ends with end-of-turn |
| --- | --- | ---: | ---: |
| Complete article | 82 / 1,000 / 2,436 / 5,075 | 11 | 1,589 |
| Continuation | 51 / 703 / 2,286 / 5,058 | 1 | 599 |
| Opening | 59 / 291 / 342 / 603 | 0 | 800 |
| X post | 13 / 35 / 68 / 943 | 0 | 700 |
| LinkedIn post | 55 / 175 / 609 / 875 | 0 | 300 |

Rejected completion tokens, min / median / p90 / max: articles 291 / 656 / 769 / 776; continuations 238 / 563 / 714 / 1,025; openings 83 / 207 / 273 / 385; X posts 129 / 257 / 257 / 258; LinkedIn posts 195 / 330 / 391 / 512. None of the rejected texts truncate at 5,137. X rejections have a median of 257 tokens against a chosen median of 35.

## Two different end-of-turn events

A natural end-of-turn is the token the pinned base model emitted before its new-token cap. Those rows have generation stop reason `end_of_turn`. A capped rejection stopped because `max_new_tokens` was reached. The stored text does not contain an end-of-turn token from the generator. Counts: X 569 capped and 131 natural; LinkedIn 1 capped and 299 natural; openings 3 capped and 797 natural; continuations 1 capped and 599 natural. Newly generated articles are included in the 580 capped rows across the whole new file. The 1,536 reused article rejections keep their earlier blog stop reasons in the repeated-prompt audit: 238 capped, 1,219 natural, and 143 reused rows whose original stop reason was not stored.

The training pack appends an end-of-turn token after the stored text and then cuts the span at 5,137. All 4,000 rejected texts fit, so every rejected training span ends with that appended token, including the capped X responses. That appended token was not generated by the rejection model. Twelve chosen documents do not fit: 11 articles and 1 continuation. Their appended token is sliced off and is not supervised. The pack is unchanged from the full-blog run.
