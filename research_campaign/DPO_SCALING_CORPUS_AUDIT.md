# Scaling corpus audit

No new rejections were generated and no scaling model was trained. The 30-topic gold file was not opened. Confirmation article text was not read. Development and confirmation ids were used only as exclusion keys.

## Counts

The ledger has 2,728 admitted blog rows: 1,642 train, 546 validation, and 540 test. All 1,642 train rows have titles. They collapse to 1,577 source families. Development and confirmation ids are in the ledger and none of them is in the train split, so the train-family count does not shrink further when those stages are removed. Validation and test stay out of the preference corpus.

Of the 1,577 eligible families, 90 titles start with "Dear SaaStr" and 1,487 do not. Checkpoint 250's blog SFT touches 1,630 source document ids. 1,565 of the eligible families are among them. Only 12 eligible families are absent from that SFT set. A large DPO corpus drawn from admitted train blogs would mostly be a second pass over documents checkpoint 250 already saw.

## Lengths and reusable rejections

Checkpoint 250 recorded supervised token counts for 1,600 complete-article rows. The median is 1,000, the 90th percentile is 2,436, and the maximum is 13,432. Eight hundred one rows are at or below 1,000. Two hundred seventy-seven exceed 2,000. Eleven exceed 5,000. Those stored counts are the SFT dataset's own token field. They are not a fresh chat-template pack, and a median of exactly 1,000 may reflect how that field was built.

Thirty-two pinned-base rejections already exist: the original 12 and the 20 extra rows from the 32-pair run. They were generated with a 768-token cap. About 1,545 eligible articles have no such rejection. Historical preference files mention 68 ids, of which 65 fall in the eligible family set.

Two of the original 12, `blog:2527` and `blog:2850`, share a train family with a lower-id sibling, `blog:2504` and `blog:2605`. A one-per-family draw that keeps the original pairs should drop those siblings rather than add a second article from the same family. The original 12 groups are otherwise distinct.

The chosen texts are full articles. The stored rejections stop at 768 new tokens. That length imbalance is already visible in the full-document pairs, where one chosen completion is 5,062 tokens and its rejection is 713. The first scaling plan does not change that construction.
