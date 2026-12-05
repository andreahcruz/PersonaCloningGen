# Scaling experiment plan

This plan is not authorized and was not executed. It keeps the current preference construction: the locked one-line blog instruction, the complete authentic article as the chosen response, and an independent pinned-base generation as the rejected response, capped at 768 new tokens.

## Nested sets

Sort is deterministic. The original 12 pairs come first. Later families are the remaining eligible train families in id order, skipping `blog:2504` and `blog:2605` so those two families are not repeated. The targets are the first 128 families, the first 512, and all 1,577.

| Set | Pairs | New base rejections | Two-pass optimizer steps |
| --- | ---: | ---: | ---: |
| Matched control, already trained | 12 | 0 | 24 |
| Next | 128 | about 96 | 256 |
| Next | 512 | about 480 | 1,024 |
| Eligible train families | 1,577 | about 1,545 | 3,154 |

The 32-pair run used 24 steps on 32 pairs, so exposure per pair was not matched to the 12-pair schedule. A fixed 24-step budget on 1,577 pairs would update 24 pairs once and leave the rest untouched. The useful comparison is two optimizer steps per pair, the same exposure as the current runs. A fixed-step design answers a different question and should not be the only scaling arm.

## Cost, from measured steps

Full-document steps on this GPU averaged 2.97 seconds. Pairs near 400 to 800 chosen tokens took 1.8 to 2.5 seconds. Pairs near 1,000 to 1,260 tokens took 3.3 to 3.4 seconds. The 5,062-token article took 8.4 seconds. The long-pair time is not the estimate for a typical article.

Using about 3 seconds for a typical pair and about 8 seconds for a pair past 5,000 tokens:

- 128 pairs, two passes: about 13 to 20 minutes of optimizer time.
- 512 pairs: about 50 to 80 minutes.
- 1,577 pairs: about 2.5 to 4.5 hours, plus the 11 articles above 5,000 tokens.

The reference cache for 24 sequences took 9 to 15 seconds. Scaled by pair count, and widened because longer articles are slower, the ranges are about 2 to 5 minutes for 128 pairs, 8 to 20 minutes for 512, and 25 to 70 minutes for the full set.

New rejections are the expensive part. A 768-token base generation is shorter than the 2,008-token development drafts, which often took around a minute. A planning range of 20 to 50 seconds each gives about 0.5 to 1.3 hours for the 128-pair set's new rejections, 2.5 to 7 hours for 512, and 9 to 21 hours for the full set. Those ranges assume one GPU and no early stop.

Storage is not the constraint. LoRA checkpoints are small. The constraint is device memory. The 5,137-token ceiling already used about 15.5 GiB on the 16 GiB GPU in the full-document run. Eleven stored complete-article rows exceed 5,000 supervised tokens, and the longest stored count is 13,432. Under the current ceiling those rows are truncated, which changes the full-document contrast. Fitting them without truncation is not supported by the measured memory headroom. The first scaling run should keep the 5,137 ceiling and record truncation rather than invent a new preference construction.

Almost all eligible families were already in checkpoint 250's blog SFT. Scaling DPO here increases preference diversity and exposure. It does not create a large corpus of articles the SFT model never saw.
