# DPO reproducibility results

Panel: the 24 development titles. This is an exploratory development comparison. The confirmation panel and the 32-topic test were not opened. Checkpoint 250 stays selected. No adapter is promoted.

Run: `experiments/EXP-20261126-002-dpo-reproducibility`. Seeds 299 and 301 were predeclared. Both produced the same adapter. Seed 301 drafts were copied from seed 299 because the weights matched, so the zero difference below is identity of the samples, not a second draw. The paired intervals describe variation across titles. They do not estimate training variance. Two seeds were not enough to do that, and in this configuration the training seed did not move the weights.

Checkpoint 250 and the original DPO drafts were reused. The stored development instruction, topic seed, and decoding match the frozen contract: temperature 0.7, top-p 0.9, repetition penalty 1.15, 2008 new tokens. Sources: `EXP-20261123-008-editors-full-screen` arm `E_checkpoint250`, and `EXP-20261124-001-authentic-dpo` arm `dpo`. New drafts use the same contract. No draft was incomplete.

Lower style and perspective distances are closer to the October train profile. A difference is the left arm minus the right arm. An interval that includes zero is unresolved.

## Full development panel

| Arm | Full style | First 200 (n) | First 400 (n) | Perspective | Words | Sentence-final | Citations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.659 | 0.687 (23) | 0.595 (19) | 0.549 | 860 | 0.542 | 0.125 |
| Original DPO | 0.592 | 0.678 (23) | 0.585 (19) | 0.407 | 935 | 0.417 | 0.083 |
| Replay, step 24 | 0.576 | 0.691 (22) | 0.585 (19) | 0.446 | 1,021 | 0.333 | 0.125 |

Original DPO minus checkpoint 250:

- Full style: −0.067 [−0.121, −0.023], n=24. The interval is on the closer side. This matches the earlier development result.
- First 200: −0.025 [−0.073, +0.023], n=22. Unresolved.
- First 400: +0.001 [−0.048, +0.053], n=16. Unresolved.
- Perspective: −0.142 [−0.225, −0.058], n=24. The interval is on the closer side.
- Topic coverage: −0.019 [−0.084, +0.042]. Unresolved.
- Words: +75 [−175, +330]. Unresolved.
- Repetition: +0.001 [0.000, +0.004].
- Shared 8-grams: −0.125 [−0.375, 0.000]. Unresolved.
- New digit count: +0.8 [−5.2, +6.6]. Unresolved.
- Sentence-final: −0.125 [−0.458, +0.208]. Unresolved.
- Citation artifacts: −0.042 [−0.208, +0.125]. Unresolved.

Replay step 24 minus checkpoint 250. Seeds 299 and 301 are the same row.

- Full style: −0.083 [−0.195, −0.008], n=24. The interval is on the closer side.
- First 200: +0.006 [−0.050, +0.060], n=21. Unresolved.
- First 400: −0.002 [−0.061, +0.056], n=15. Unresolved.
- Perspective: −0.102 [−0.220, +0.003], n=24. Unresolved. The original adapter’s perspective interval on this same panel excludes zero. The replay-minus-original perspective interval also includes zero, so the two adapters are not separated from each other.
- Topic coverage: +0.016 [−0.064, +0.092]. Unresolved.
- Words: +161 [−111, +419]. Unresolved.
- Repetition: 0 [0, 0].
- Shared 8-grams: −0.125 [−0.375, 0.000]. Unresolved.
- New digit count: +4.3 [−2.4, +11.0]. Unresolved.
- Sentence-final: −0.208 [−0.417, 0.000]. Unresolved.
- Citation artifacts: 0.000 [−0.208, +0.208]. Unresolved.

Replay minus original DPO: every interval above includes zero, including full style −0.016 [−0.089, +0.044]. The largest absolute weight difference between those adapters is 5.33e-5. The development panel does not separate them.

Seed 299 minus seed 301 is 0 on every metric, because the texts are the same text.

## What the intervals do and do not say

The title-level interval for full style still favors both the original adapter and the replay over checkpoint 250. First-200 style, first-400 style, length, topic coverage, repetition, source overlap, new digits, completion, and citation artifacts stay unresolved on the 24-title panel. Perspective favors the original adapter over checkpoint 250 and stays unresolved for the replay.

There is no measured variation across training runs. The two seeds produced one trajectory. That is a limitation of this recipe, recorded in `DPO_PREFERENCE_MARGIN_ANALYSIS.md`.
