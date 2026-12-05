# Preference-pair characteristics

The original set and the two new sets each contain 12 train-only articles: 2 titles that start with “Dear SaaStr” and 10 conventional titles. The new sets were matched to the original lengths and do not share ids or family ids with it or with each other. No rejection was filtered out, so no alternate was used. Rejected answers are pinned-base generations capped at 768 new tokens. Chosen answers are the authentic articles. These are not factual-equivalence judgments.

| Set | Mean chosen words | Mean rejected words | Style gap | Perspective gap | Rejected topic coverage | 8-gram Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 843.3 | 526.3 | +0.942 | −0.142 | 0.860 | 0.000 |
| Dataset A | 832.4 | 510.4 | +0.994 | +0.041 | 0.794 | 0.000 |
| Dataset B | 834.9 | 527.8 | +1.132 | −0.111 | 0.915 | 0.000 |

The style gap is rejected distance minus chosen distance, so a positive gap means the pinned-base draft is farther from the October style profile than the authentic article. That gap is present in all three sets. The perspective gap changes sign: in the original set and dataset B the rejected draft is closer on perspective than the authentic article, and in dataset A it is slightly farther. Shared 8-grams between chosen and rejected text round to zero. Topic coverage of the rejected drafts stays high. The prompt is the title, so some topic overlap is built into the construction.

At the training length of 896, datasets A and B each truncate 3 of 12 chosen completions and none of the rejected completions. Mean chosen completion length is 672 tokens for A and 686 for B. Mean rejected completion length is 655 and 680. The original set contains the 3,975-word article `blog:236`, and the matched long articles are `blog:260` (4,015 words) and `blog:428` (3,715 words).

At initialization the policy and the frozen reference match, so the DPO margin is zero. The reference’s own sequence log probability is lower for the chosen article than for the rejected draft: −608 for dataset A and −538 for dataset B, or −0.87 and −0.75 per token. The reference does not start out assigning the authentic article a higher per-token probability.

After 24 steps the mean margin is 26.9 on the original replay, 28.6 on dataset A, and 30.7 on dataset B. Every rejected completion is less likely than the reference on all three runs. The share of that margin coming from the rejected-log-probability drop is 0.95, 0.95, and 0.95. Chosen log probability rises on 7, 10, and 12 of the 12 pairs. The new sets reproduce the rejected-response suppression. They do not reproduce the development style interval.

Across these three datasets, a near-zero training loss and a large rejected-side margin sit next to development results that disagree. Dataset B’s final margin is the largest, and its step-24 full-style mean is the closest of the three step-24 policies to checkpoint 250. That is an association in a set of three. It is not a cause, and it is not a reason to train a larger set or to change beta from this run.
