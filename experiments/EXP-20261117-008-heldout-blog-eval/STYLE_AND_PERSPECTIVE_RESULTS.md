# Style and perspective

Distances use a reference built only from eligible held-out articles that were not generation prompts: 343 Dear SaaStr articles and 10 conventional articles. The profile was not fit to the drafts. Lower is closer. The legacy corpus profile was not used for the decision, because its validation slice can include articles from this recovered pool.

The two strata have 40 prompts each, so the unweighted pool and an equal-stratum average are the same comparison. Weighting by the eligible pool, 383 Dear SaaStr and 50 conventional, is reported beside it. That weighted figure has no interval.

| | Equal-stratum / pooled mean difference | 95% interval | Pool-weighted mean difference |
| --- | ---: | --- | ---: |
| Full-draft style | +0.034 | [−0.045, 0.125] | −0.007 |
| First 200 words | −0.050 | [−0.120, 0.016] | |
| Perspective | +0.043 | [−0.040, 0.126] | −0.031 |

A positive difference means the all-blog draft is farther from the held-out reference than checkpoint 250. None of these pooled intervals excludes zero. The pool-weighted style difference is about zero because the Dear SaaStr point estimate is slightly closer and the conventional point estimate is farther.

A blind `qwen2.5:14b` reading of eight pre-specified prompts, with order randomized and model names hidden, parsed a winner for six. Three went to each adapter. Two conventional responses were not valid JSON and were not scored. This is not human ground truth. It agrees with the metrics that there is no consistent winner.

The all-blog run also changed token count, step count, schedule length, and task mix. These gaps are not an estimate of what the 434 recovered articles would do by themselves.
