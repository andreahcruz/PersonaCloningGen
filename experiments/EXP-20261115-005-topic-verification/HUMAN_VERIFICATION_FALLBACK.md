# Human verification fallback

The automated accept rate on the fresh sample was 92% suitable, short of the 95% bar, with events, a job pitch, and link titles still in the accept set. A person can finish a useful social set without labeling 7,806 posts.

Review only rows the verifier marks `ACCEPT`. On this sample that was 103 of 140, and 8 needed to be thrown out. Do not review the generator's raw accepts that the verifier already rejected, except as a spot check. Do not invent a topic the model did not propose. If the topic is wrong, reject the row. Do not replace it with a generic instruction.

A practical first batch:

| Slice | Rows to review | Why this slice |
| --- | ---: | --- |
| LinkedIn arguments and anecdotes the verifier accepts | 150 | Longer posts, higher style value, 61 of 70 LinkedIn rows were accepted here |
| X arguments and questions the verifier accepts | 100 | Skip sub-20-word asides unless the topic is clearly a SaaS opinion |
| Total | 250 | About four hours at one minute a row |

Expect to keep roughly 90% if this sample's 8-in-103 rate holds. That is about 220 topic-conditioned posts, not thousands. Two hundred clean pairs are enough to add to the blog file. They are not enough to claim the whole social corpus is labeled.

The same person should not tune the prompt on the rows they just accepted and then call those rows a new validation set. A later prompt change needs a new sample.
