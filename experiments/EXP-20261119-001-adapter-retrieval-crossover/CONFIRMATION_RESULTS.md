# Confirmation results

24 topics, disjoint from the screening 12 and from the frozen test file. Three adapters that passed or were carried by the predeclared gate: checkpoint 250, seed 43, and blog-only step 215. Three conditions: retrieval off, the same frozen dense passages, and two frozen train-only style excerpts (160 words each, identical for every topic, few digit tokens). n=24 paired topics. October style is lower-is-closer. Intervals are 95% paired bootstraps, seed 298.

## Means

| Arm | Condition | Full style | Fixed-200 | Perspective | URL-draft rate | Money strings | Evidence 12-grams | Words |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| checkpoint 250 | off | 0.723 | 0.879 | 0.552 | 0.17 | 3.58 | 0 | 676 |
| seed 43 | off | 0.731 | 0.830 | 0.608 | 0.33 | 3.79 | 0 | 705 |
| blog 215 | off | 0.742 | 0.898 | 0.675 | 0.17 | 3.58 | 0 | 679 |
| checkpoint 250 | style | 0.743 | 0.911 | 0.794 | 0.17 | 3.67 | 0 | 620 |
| blog 215 | style | 0.815 | 0.906 | 0.775 | 0.04 | 3.13 | 0 | 564 |
| seed 43 | style | 0.852 | 1.004 | 0.808 | 0.04 | 2.67 | 0 | 537 |
| blog 215 | dense | 1.043 | 0.976 | 1.090 | 0.08 | 2.29 | 17.5 | 483 |
| checkpoint 250 | dense | 1.169 | 0.846 | 0.876 | 0.00 | 4.29 | 22.0 | 471 |
| seed 43 | dense | 1.188 | 1.023 | 0.978 | 0.08 | 3.75 | 7.0 | 436 |

## Retrieval off versus checkpoint 250

| Arm | Mean style difference | 95% interval | p |
| --- | --- | --- | --- |
| seed 43 | +0.008 | [−0.078, +0.093] | 0.86 |
| blog 215 | +0.019 | [−0.099, +0.144] | 0.78 |

Neither interval excludes zero. Both are wider than ±0.05. Checkpoint 250 has the best mean. That is not a demonstrated ranking among the three adapters.

## Effect of adding dense retrieval, within adapter

Style and perspective differences are dense minus off. Positive is farther from the author.

| Arm | Style mean | Style interval | Perspective mean | Perspective interval |
| --- | --- | --- | --- | --- |
| checkpoint 250 | +0.446 | [+0.072, +0.887] | +0.324 | [+0.125, +0.616] |
| seed 43 | +0.457 | [+0.126, +0.873] | +0.370 | [+0.073, +0.861] |
| blog 215 | +0.302 | [+0.092, +0.566] | +0.415 | [+0.164, +0.724] |

Dense retrieval makes every adapter’s full-draft style and perspective worse. The intervals exclude zero. Checkpoint 250’s median style change is +0.112, so the mean is larger than the typical topic, and the direction is not a single outlier.

Between adapters on the dense condition, blog 215’s style mean is 0.125 closer than checkpoint 250, interval [−0.577, +0.317]. Seed 43 is 0.019 farther, interval [−0.236, +0.241]. Neither excludes zero. The screening hint that seed 43 or blog 215 might pass checkpoint 250 under retrieval does not replicate as a demonstrated difference.

Copying is concentrated. Shared 12-grams with the evidence are nonzero on 4 of 24 checkpoint-250 drafts (max 214), 4 of 24 seed-43 drafts (max 93), and 5 of 24 blog-215 drafts (max 214). The medians are 0. The means (22, 7, and 18) are those tails. The paired intervals for the copy counts are wide and the permutation p-values are above 0.05. Long copying happens, and it is not the typical draft.

URL-draft rates fall toward zero for checkpoint 250 (0.17 to 0.00). The paired URL-count interval for that arm excludes zero on the earlier within-arm calculation (−0.33, [−0.67, −0.08]) while the permutation p is 0.13. Money-string means do not fall by a demonstrated amount for any arm.

## Style excerpts

The excerpts are the same two train-only openings for every topic, with a sentence that says to match voice and not to treat them as facts. That sentence is a prompt difference from retrieval-off. Token budget is 320 words against a longer and topic-varying dense block, so this is not an isolated causal contrast.

No draft shared a 12-gram with the excerpts.

| Arm | Style minus off, full style | Interval | Perspective minus off | Interval |
| --- | --- | --- | --- | --- |
| checkpoint 250 | +0.020 | [−0.099, +0.156] | +0.242 | [+0.059, +0.482] |
| seed 43 | +0.121 | [+0.018, +0.235] | +0.200 | [+0.055, +0.357] |
| blog 215 | +0.073 | [−0.033, +0.196] | +0.100 | [−0.039, +0.259] |

Checkpoint 250 remains the closest mean under this condition (0.743). Seed 43 is farther than checkpoint 250 by +0.108, interval [+0.003, +0.229], p=0.08. Blog 215’s gap versus checkpoint 250 includes zero. The excerpts do not improve October style for any arm. They move checkpoint 250 and seed 43 perspective the wrong way.

## What was not run

Step 429 was left out. The four-arm screen and the confirmation matrix, including condition C, finished inside the wall clock, and another adapter would not have changed the decision rule already applied. LightRAG was not queried.
