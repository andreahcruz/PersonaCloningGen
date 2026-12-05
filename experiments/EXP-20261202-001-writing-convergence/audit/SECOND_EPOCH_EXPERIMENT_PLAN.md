# Second-epoch plan

This experiment asks whether more supervised updates help. It is not the order experiment. Running it on the old schedule would mix the two questions. Running it at the original 2e-5 peak would repeat the rate that rewrote the blogs during the first coverage pass.

## Recommendation

Wait for the matched interleaved run and its four-prompt screen. Start the second epoch from the interleaved final checkpoint if that screen keeps both blogs finished and does not move LinkedIn or X past the step-120 and step-3632 band. If the interleaved run is blocked, do not start a second epoch from coverage step 3632. That checkpoint already carries the short-only tail.

Use a fresh AdamW. The coverage optimizer state belongs to the exhausted-pool schedule and to a learning rate that has already decayed to 2e-6. Carrying it into a new phase would hide the new schedule inside an old momentum buffer. A fresh optimizer makes the second epoch a separate phase.

Do not restart at 2e-5. The first coverage pass used 2e-5 and the blog style distance worsened through the middle checkpoints before DPO pulled two blogs back. A continued peak of 5e-6, cosine down to 1e-6, warmup of 3% of the new step count, is the proposed rate. It is below the rate that moved the blogs and above the 2e-6 floor at which the short-post tail was trained.

## Exposure

- Same 14,525 rows, one more visit, using the same proposed order.
- Supervised tokens: another 3,490,389.
- Checkpoints at 10, 25, 50, 75, and 100 percent of the new run.
- Stop after the 50% checkpoint if the four-prompt screen loses a finished blog or the LinkedIn draft collapses below about 80 words while leaving the requested topic. That stop is a development rule, not a promotion rule.
- Expected step time about 8,000 seconds if the full epoch runs.

The development screen stays the four prompts already used. It does not open the reserved sets and it is not a final evaluation.
