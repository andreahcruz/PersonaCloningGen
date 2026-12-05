# DPO preference quality

The latest pairs are the 580 rows in `raw/preference_pairs.jsonl`. The distribution is `DPO_PREFERENCE_DISTRIBUTION.csv`. Training executed 579 steps. One pair did not fit the 2,048 limit, and its id was not logged separately. Counts below are the constructed file.

Chosen and rejected responses share one `prompt` field by construction. The audit confirmed that field is the only instruction either side sees.

## Latest campaign

| Corruption | Pairs | Medium | What the rejected side is | Rejected is shorter |
| --- | ---: | --- | --- | ---: |
| `blog_unfinished` | 200 | blog | the authentic post cut at 35% and closed with "and" | 200 of 200 |
| `blog_repetitive` | 100 | blog | a repeated passage | 99 of 100 |
| `x_overlong` | 160 | X | the authentic post repeated until it passes 280 characters | 0 of 160 |
| `linkedin_unfinished` | 80 | LinkedIn | the authentic post cut at 35% | 80 of 80 |
| `figures_changed` | 40 | blog | the same text with dollar amounts replaced | 0 of 40 |

By medium: blog 340, X 160, LinkedIn 80. By source task: persona 499, topic 41, realization 40. The 41 topic pairs are LinkedIn 22 and X 19. There are no opening pairs, continuation pairs, guided pairs, dense pairs, or style pairs.

All 40 figure prompts contain the words "supplied figures" and a dollar amount. Those 40 rows are `kind: realization`, so the figures were in the prompt. They are grounded instruction-following pairs. The other 540 pairs compare an authentic author text with a corrupted version of that same text. They supervise author-content preservation. They do not teach the model to use a supplied fact that was absent from the prompt.

## Length

The set does not reward shortness in general.

- Blog and LinkedIn unfinished pairs prefer the longer authentic text.
- X overlong pairs prefer the shorter authentic post against a repeated post that breaks the platform limit.
- Figure pairs keep the length and change the numbers. The training log showed those margins much smaller than the truncation margins.

LinkedIn has only the unfinished corruption. A LinkedIn pair teaches "finish the post," and it does not teach "stop at a developed LinkedIn length." There is no pair whose rejected side is an overly long LinkedIn draft of similar content. The development screen is consistent with that gap: DPO step 579 wrote a 51-word LinkedIn post, while coverage step 3632 wrote 357 words. This audit does not treat that single draft as proof, and the preference design does not contain a counterexample to brevity on LinkedIn.

## Order and historical campaigns

The constructed file is grouped. It starts at `pref-0000`, an `x_overlong` persona pair, and ends at `pref-0579`, a `figures_changed` realization pair. Pair types were not interleaved. Figure pairs, which the log showed were the weakest margin, arrived at the end of a constant 5e-7 run.

Historical multitask DPO used 4,000 pairs, two visits, 8,000 steps, beta 0.1, learning rate 5e-7, and a 5,137 ceiling, starting from checkpoint 250. X and LinkedIn each shared one prompt across their pairs. That campaign is pass 2, which stays immutable. The blog-only DPO of 1,577 pairs is a different run and is not part of the 579-pair set.

No Qwen judge was used. Defect labels come from the builder's corruption type, not from a model grade.

## What a stronger set needs

- LinkedIn pairs that prefer a developed post over both a fragment and an over-long draft, so length is not the only difference.
- Topic-conditioned X and LinkedIn pairs that share the instruction and differ in whether the response stays on the requested topic, with lengths kept close.
- Blog coherence and repetition pairs, which the current 100 repetitive pairs only begin to cover.
- Context pairs only when the prompt actually contains the context. Figure edits only when the figures are in the prompt, as the current 40 already do.
- An interleaved pair order, so truncation, topic, and figure pairs appear at every stage of the constant learning rate.

Do not build chosen texts from the reserved blog families, the 64-title panel, the social reserves, or the development-screen drafts.
