# Topic labeling is frozen

Checkpoint 250 stays the selected adapter. SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No further classifier or verifier prompt search is authorized by this study. The social corpus was not bulk-labeled. `october-2026.v1` was not changed. RAG indices and the demo were not rebuilt. Design A and the topic-label experiments stay as recorded.

## What the last repair pass actually showed

`EXP-20261115-007-automated-topic-repair` accepted 169 of 250 candidates, rejected 23, and abstained 58. Accepted supervised tokens were 33,389. One hundred thirty-one accepts kept the original topic. Thirty-eight accepts use a rewrite that has no audit. No row is a human label. The pass does not replace the earlier fresh audit of 95 suitable labels out of 103 accepts, and it does not produce a new precision estimate.

On the 27 already audited cases, all 7 bad-content posts were rejected and none of the 7 bad original topics was accepted unchanged. The same pass kept only 7 of 13 known-good topics. Three good topics were abstained and three were replaced. One accepted rewrite, "unnecessary strategist hire in startups," still states the conclusion. A 14B verifier can accept a rewrite that changes the subject. That is a false rejection of a good topic, followed by an unaudited substitute.

## Why another labeling round is the wrong cost

The 250-row batch already had topics. It still took 551 local model calls and 3,344 seconds, about 13.4 seconds and 2.2 calls per row. Scaling that loop, using the same seconds as a low estimate, is about 6 hours for 1,654 non-short eligible social posts, about 29 hours for 7,806 topic-eligible posts, and about 34 hours for all 9,199 admitted-train social posts. Posts without a topic need a generation call before the loop. The full pool would contain more rejects and abstentions than this accept-heavy batch.

Adding the 169 accepts to the 1,640 ordinary blogs would leave blogs at about 98.4 percent of supervised tokens. Social text would be under 2 percent, and below the 108,589 social tokens already in checkpoint 250. Thirty-eight of those topics would still be unchecked rewrites. That is less style coverage than the adapter we already have, with a weaker label guarantee.

The user is not going to approve social topics one post at a time. Automatic repair does not create the missing approval, and it spends the error budget on false rejections and unaudited rewrites. Further topic-label iteration is deferred for those three reasons: false rejections of known-good topics, 38 unaudited rewrites inside the accept set, and a processing cost that still would not make social text a meaningful share of the loss.
