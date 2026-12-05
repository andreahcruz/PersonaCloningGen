# Automated outcomes for the 250-row batch

Every row already had a `topic-verify-v1` accept from `qwen2.5:32b`. This pass checked it again with deterministic rules and `qwen2.5:14b`, then allowed at most two repairs. No row is human-approved. The 169 accepts are not a new precision estimate. The earlier 95-of-103 audit still stands, and it was a different sample.

The pass used 551 model calls and 3,344 seconds, about 13.4 seconds and 2.2 calls per row.

## Decisions

| Decision | LinkedIn | X | Total | Share |
| --- | ---: | ---: | ---: | ---: |
| `AUTO_ACCEPT` | 114 | 55 | 169 | 67.6% |
| `AUTO_REJECT`, content type | 6 | 9 | 15 | 6.0% |
| `AUTO_REJECT`, topic error | 3 | 5 | 8 | 3.2% |
| `ABSTAIN_UNCERTAIN` | 27 | 31 | 58 | 23.2% |
| Rows | 150 | 100 | 250 | 100% |

Accepted supervised tokens are 28,874 on LinkedIn and 4,515 on X, 33,389 in total. The batch before this pass had 42,377.

Accepted classes: LinkedIn 102 arguments and 12 anecdotes. X 16 arguments, 25 short observations, 7 questions, and 7 anecdotes.

## Repairs

| Repairs used | Accept | Reject | Abstain |
| ---: | ---: | ---: | ---: |
| 0 | 131 | 21 | 0 |
| 1 | 30 | 2 | 0 |
| 2 | 8 | 0 | 58 |

One hundred thirty-one accepts kept the original topic. Thirty-eight accepts use a rewritten topic. Those 38 rewrites have no audit label. Fifty-eight rows stayed unresolved after both repairs and were abstained rather than forced into the accept set.

## Against the one-pass verifier

The one-pass verifier had accepted all 250. This pass withholds 81 of them: 15 content rejects, 8 topic rejects, and 58 abstentions. The content rejects include the audited event listing `linkedin:730`, the rocketship hiring post `linkedin:1749`, the quoted session `linkedin:1049`, and the Quora pointer `x:22096`. The copied punch line `x:10049` is rejected. That is the useful change.

The same pass also rewrites topics the earlier audit had kept, including the slow-quarter subject on `linkedin:1331`. A rewrite can be accepted by the 14B verifier and still be the wrong subject. Those rows are not training-ready.

## What is not claimed

There is no new human-labeled ground truth for the 169 accepts. Model agreement, including agreement between 32B and 14B, is not that ground truth. Posts that were rejected or abstained stay in the source corpus. Their author text was not rewritten, and they did not receive a generic topic.
