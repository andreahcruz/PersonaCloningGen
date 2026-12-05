# Task dynamics across the three multitask passes

Source: the pre-update step logs and the preference panels at steps 0, 4,000, 8,000, and 12,000. Gradient norm is the full-adapter norm on the step that used that pair. It is not a split of one update into task contributions. A larger norm on an X step does not measure how much that step caused the later style change.

## Orders

Each pass visits all 4,000 ids once. Pass 3 matches the pass-1 id set, shares no prefix with pass 2, and matches pass 2 at zero positions. It is not a partial replay. The seeds were `2984000`, `2984001`, and `2984002`.

Expected counts per 1,000 steps are 400 articles, 150 continuations, 200 openings, 175 X posts, and 75 LinkedIn posts. Pass-3 quarters are:

| Quarter | Article | Continuation | Opening | X | LinkedIn |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 408 | 152 | 194 | 171 | 75 |
| 2 | 403 | 132 | 206 | 187 | 72 |
| 3 | 394 | 174 | 190 | 168 | 74 |
| 4 | 395 | 142 | 210 | 174 | 79 |

No task is concentrated at either end. Supervised tokens repeat exactly: articles 3,063,045, continuations 942,602, openings 395,431, LinkedIn 176,239, and X 205,768 in every pass.

## Pre-update means

| Task | Pass | Loss | Margin | Grad | Update | Chosen delta | Rejected delta | Chosen per token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Article | 1 | 0.00259 | 29.86 | 0.672 | 1.42e-4 | −11.8 | −310 | −2.103 |
| Article | 2 | 7.8e-10 | 36.30 | 4.0e-7 | 6.7e-5 | −19.8 | −383 | −2.109 |
| Article | 3 | 2.6e-11 | 45.15 | 1.3e-8 | 1.2e-5 | −24.4 | −476 | −2.113 |
| Continuation | 1 | 0.00266 | 22.32 | 0.619 | 1.23e-4 | −8.2 | −231 | −2.140 |
| Continuation | 2 | 2.3e-6 | 26.52 | 0.0010 | 7.9e-5 | −14.5 | −280 | −2.145 |
| Continuation | 3 | 1.9e-8 | 33.68 | 5.7e-6 | 1.2e-5 | −17.1 | −354 | −2.149 |
| Opening | 1 | 0.00305 | 15.42 | 0.483 | 1.45e-4 | −5.2 | −159 | −2.135 |
| Opening | 2 | 3.1e-6 | 21.61 | 6.1e-4 | 7.3e-5 | −7.8 | −224 | −2.145 |
| Opening | 3 | 3.6e-7 | 25.30 | 7.5e-5 | 1.6e-5 | −9.9 | −263 | −2.152 |
| LinkedIn | 1 | 0.00707 | 20.21 | 1.040 | 1.36e-4 | −5.9 | −208 | −2.557 |
| LinkedIn | 2 | 1.2e-7 | 22.05 | 5.1e-5 | 8.0e-5 | −11.6 | −232 | −2.584 |
| LinkedIn | 3 | 2.9e-8 | 27.91 | 1.7e-5 | 1.7e-5 | −19.2 | −298 | −2.619 |
| X | 1 | 0.0220 | 15.91 | 2.096 | 1.70e-4 | −8.9 | −168 | −3.231 |
| X | 2 | 8.2e-5 | 18.52 | 0.0272 | 1.07e-4 | −6.4 | −192 | −3.185 |
| X | 3 | 2.4e-7 | 24.14 | 7.6e-5 | 2.0e-5 | −8.5 | −250 | −3.240 |

The X chosen-per-token values are −3.231, −3.185, and −3.240. The rejected-per-token values for X are −2.277, −2.373, and −2.609.

Loss is below 0.001 on every pass-3 visit. It was already below 0.001 on 1,572 of 1,600 article visits in pass 1 and on all 1,600 article visits in pass 2. X was the only task with a clearly larger pass-2 gradient, 0.027 against about 4e-7 for articles. In pass 3 that X gradient falls to 7.6e-5, the same order as the opening gradient. X steps do not increasingly dominate pass 3.

## Panels after each completed pass

Chosen and rejected sequence deltas versus the frozen checkpoint-250 reference:

| Task | Step 4,000 chosen / rejected | Step 8,000 | Step 12,000 |
| --- | ---: | ---: | ---: |
| Article | −14.9 / −338 | −23.5 / −459 | −26.2 / −503 |
| Continuation | −10.7 / −247 | −16.4 / −345 | −18.1 / −372 |
| Opening | −6.2 / −200 | −9.3 / −251 | −10.9 / −276 |
| LinkedIn | −5.4 / −206 | −18.2 / −287 | −19.9 / −316 |
| X | −5.3 / −170 | −8.0 / −239 | −9.8 / −269 |

Article per-token chosen log probability moves only from −2.093 at step 0 to −2.105, −2.112, and −2.115. The sequence sums keep drifting down, and the rejected sequences move much farther than the chosen sequences. Rejected suppression intensifies in every task between steps 8,000 and 12,000. Chosen per-token probabilities barely move.

The adapter still moves. Pass-3 update norms are about 1e-5 to 2e-5 while gradients are near zero. AdamW weight decay remains 0.01, so a near-zero gradient does not mean a zero parameter update. The second moment mostly decays, as reported in the resume audit, while the weights continue to change.

The logs are consistent with continued saturated preference updates and weight decay. They do not isolate that mechanism from task interference. They do not show an X-gradient takeover in pass 3, and the pair order is not skewed enough to explain the endpoint by itself.
