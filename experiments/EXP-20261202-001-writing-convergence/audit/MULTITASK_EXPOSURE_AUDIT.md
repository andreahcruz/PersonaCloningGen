# Multitask exposure

The visit order was reconstructed by replaying `coverage_order()` on `metrics/coverage_packed.pkl` with seed 29872 and aligning each step to `metrics/coverage_s2048.jsonl`. The replay produced 14,525 unique ids and 3,632 steps, matching the log. The order is in `ACTUAL_TRAINING_ORDER.csv`. Charts are `training_order_exposure.svg` and `context_conditioning_exposure.svg`.

## What the sampler does

Each packed row is shuffled inside one pool: long persona, social persona, topic, dense, realization, guided, or style. Every optimizer step takes one row from long, one from social, one from topic, and one from the context list. The context list drains dense, then realization, then guided, then style. When a pool is empty, the slot falls through to any remaining pool.

That is interleaved only while every pool still has rows. It then becomes a long run of whatever remains. What remains is persona X.

## Intervals

Windows are 0–10, 10–25, 25–50, 50–75, and 75–100 percent of the 3,632 steps. The finer window is 100 steps, about 2.8% of the run, which is wide enough to smooth one unlucky batch and narrow enough to show the pool-exhaustion boundary near step 1,816.

| Steps | Loss | Learning rate | Long-form token share | Topic rows | Longest same-medium run |
| --- | ---: | --- | ---: | ---: | ---: |
| 1–363 | 2.255 | 1.85e-7 to 2.0e-5 | 0.920 | 363 | 2 |
| 364–908 | 2.215 | 1.78e-5 to 1.98e-5 | 0.886 | 545 | 3 |
| 909–1816 | 2.133 | 1.14e-5 to 1.78e-5 | 0.915 | 610 | 3 |
| 1817–2724 | 2.674 | 4.79e-6 to 1.14e-5 | 0.499 | 0 | 128 |
| 2725–3632 | 2.682 | 2.00e-6 to 4.79e-6 | 0.000 | 0 | 121 |

Through step 1,816 every step still mixes a long persona row, a social persona row, and a context row. Dense is gone after about step 379. Realization is gone before step 500. Guided and style are gone by step 1,816. After that, topic rows are gone and the run is persona only. The last quarter is 3,457 X rows and 172 LinkedIn rows.

Token-weighted learning rate across the whole run:

| Medium | Supervised tokens | Token-weighted learning rate |
| --- | ---: | ---: |
| Blog | 1,917,426 | 1.604e-5 |
| Continuation | 470,188 | 1.559e-5 |
| Opening | 290,568 | 1.560e-5 |
| Dear SaaStr | 135,446 | 1.543e-5 |
| Q&A | 17,679 | 1.573e-5 |
| LinkedIn | 179,640 | 1.158e-5 |
| X | 479,442 | 9.37e-6 |

Blogs received about 1.7 times the learning-rate exposure of X, per supervised token. LinkedIn sits between them because some LinkedIn rows were drawn in the first half and the rest arrived in the late tail.

## Loss

Training loss fell while the mix still contained long rows, then rose by about 0.54 once the steps became short persona posts. Coverage did not log a holdout loss. The chart leaves that series out. The rise is measured. It is not, by itself, evidence that the model got worse: the loss is a token mean, and a step of four short posts is a different distribution from a step that contains a blog.

## What this can explain

The schedule can explain a blog-versus-social difference. Long-form and context tasks were concentrated in the high-learning-rate half. Most X tokens were concentrated in the low-learning-rate half. That is a demonstrated difference in exposure.

It is not a demonstrated cause of the checkpoint scores. The same run also changed the mixture, the loss scale, and the amount of topic supervision. A matched rerun that keeps every row, the loss, the batch, and the learning-rate formula, and changes only the order, is the comparison that can separate order from those other changes.

The first half was already mixed. The imbalance is the late short-only tail and the early draining of dense, realization, guided, and style, not a complete absence of interleaving.
