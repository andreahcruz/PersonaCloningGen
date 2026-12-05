# Screening results

96 generations: 4 models × 12 topics × retrieval off and frozen dense retrieval. October style and perspective are lower-is-closer. The reference profile excludes both the screening and confirmation source articles (49 Dear SaaStr and 461 conventional validation blogs remain). Paired differences are the other arm minus checkpoint 250, topic by topic, 95% bootstrap, 10,000 resamples, seed 298.

## Means

| Arm | Condition | Full style | Fixed-200 style | Perspective | URL-draft rate | Money strings | Name spans | Evidence 12-grams | Words |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| checkpoint 250 | off | 0.692 | 0.815 | 0.620 | 0.00 | 8.58 | 13.50 | 0 | 729 |
| blog 215 | off | 0.705 | 0.748 | 0.636 | 0.17 | 6.17 | 13.42 | 0 | 622 |
| seed 43 | off | 0.729 | 0.871 | 0.482 | 0.25 | 12.50 | 15.33 | 0 | 563 |
| base | off | 1.836 | 1.488 | 0.883 | 0.08 | 0.83 | 4.92 | 0 | 419 |
| seed 43 | dense | 1.044 | 0.902 | 0.888 | 0.17 | 3.42 | 2.00 | 0.58 | 559 |
| blog 215 | dense | 1.037 | 0.961 | 0.844 | 0.17 | 5.42 | 24.33 | 34.17 | 517 |
| checkpoint 250 | dense | 1.164 | 0.913 | 0.883 | 0.08 | 3.92 | 2.42 | 0.58 | 434 |
| base | dense | 1.489 | 1.112 | 1.134 | 0.00 | 1.17 | 1.17 | 0.83 | 329 |

Blog 215’s dense style mean (1.037) is slightly closer than seed 43 (1.044). The table order above follows the predeclared rank key only after the gate, and the two means are not separable.

## Paired style versus checkpoint 250

| Arm | Condition | Mean difference | 95% interval | p |
| --- | --- | --- | --- | --- |
| base | off | +1.144 | [+0.931, +1.372] | <0.001 |
| base | dense | +0.324 | [−0.191, +0.739] | 0.22 |
| seed 43 | off | +0.037 | [−0.085, +0.151] | 0.57 |
| seed 43 | dense | −0.121 | [−0.705, +0.373] | 0.64 |
| blog 215 | off | +0.013 | [−0.119, +0.148] | 0.86 |
| blog 215 | dense | −0.127 | [−0.701, +0.395] | 0.66 |

## What is and is not shown

Without retrieval, checkpoint 250 has the best mean full-draft style. Seed 43 and blog 215 sit within 0.05, and both intervals include zero and are wider than ±0.05. That is not a demonstrated difference. The base model is farther, and that interval excludes zero.

With retrieval, every finetuned mean gets worse. Seed 43 and blog 215 have slightly better dense means than checkpoint 250. Both intervals include zero and span several tenths. A sign change on a 12-topic mean is not a demonstrated reversal. Blog 215’s dense drafts share 34 twelve-grams with the evidence, against 0.58 for checkpoint 250 and seed 43. That style mean is not a voice win.

Name-span counts drop for checkpoint 250 and seed 43 when evidence is added, and rise for blog 215. The name detector also flags title-case headings, so the count is not a hallucination rate. See `FACTUAL_SCORER_AUDIT.md`.

## Gate, applied as frozen

Eligibility required style no more than 0.05 worse than checkpoint 250 on both conditions, and an unsupported-URL draft rate no more than 0.10 higher on retrieval-on.

- Seed 43: off +0.037, dense mean better, URL rate 0.17 versus 0.08. Eligible.
- Blog 215: off +0.013, dense mean better, URL rate 0.17 versus 0.08. Eligible. Copying is recorded and does not change the predeclared gate.
- Base: off style is 1.14 worse. Not eligible.

Confirmation uses checkpoint 250, seed 43, and blog 215. Step 429 was not run.
