# Scaled EDITORS training

This is a longer model-adapted run. It uses the paper's rank, alpha, dropout, projection targets, subspace size, sequence length, epoch counts, learning rate, warmup ratio, and weight decay. The local corpus is 569 automatic statements from 96 train documents. That is much smaller than a paper-scale corpus. Eight epochs on 96 documents drive the style losses down to 0.26, 0.36, and 0.25. Those losses are a fit to this corpus, not evidence that the published data scale was reproduced.

The EXP-007 adapters were not overwritten. Their hashes still match. Checkpoint 250 was not modified. Unsloth was not imported.

## Budget

A four-step probe at 1,000 tokens, rank 8, alpha 16, and dropout 0.1 took 1.02 seconds per step and peaked at 7,250.7 MiB. The training budget was therefore two diagnostic epochs and eight style epochs, with a cap of 1,200 steps per adapter. The cap was not reached.

| Run | Steps | Last loss | SHA-256 |
| --- | ---: | ---: | --- |
| Diagnostic | 1,138 | 3.506 | `309aad0706639c3c3ad5f7f5f3a99d467b5299deca27d4451f231ee765513dc5` |
| Ordinary style | 768 | 0.259 | `0af29b3fa1c3c3076a13c537b200e83a97e063e19e68a9d59eca319d00ce8a02` |
| EDITORS style | 768 | 0.360 | `1d23b527407b449ab714e7b0ba7a3a48f36767bc3c08b57552b1a4cdec2d3e29` |
| Random-subspace style | 768 | 0.248 | `629a556ceddf85f42f074d959229751b6dea3a0954f176c45305b5eb8e40bed0` |

All 96 QKV bases were learned. Peak allocated memory during training was 10,887.6 MiB. The random control uses a seed-298 orthonormal basis of the same width and rank. It is not a learned content subspace.

The corpus keeps factual drift. It drops statements under six words, exact duplicates, and rewrites that match the source sentence. Thirty-three of 569 statements still match a residual rhetoric pattern. Mean statement length is 15.0 words. Evaluation ids were excluded.

## Full-length screen

Same 24 development titles, chat title instruction, and decoding contract as EXP-20261123-008. The historical promotion rule was not used to select a model. Checkpoint 250 scores are the earlier run under that same protocol. Generation rows were written twice with identical text; scoring keeps one row per arm and title.

Deflation hooks fired during cached generation. The EDITORS arm recorded 3,575,712 hook calls.

| Arm | Full style | First 200 | First 400 | Perspective | Topic | Words | Sentence-final | Citations | New digits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B new deflation only | 1.996 | 1.759 | 1.390 (16) | 0.581 | 0.846 | 436 | 0.46 | 0.13 | 5.0 |
| C scaled ordinary style | 0.799 | 0.824 | 0.690 (23) | 0.498 | 0.747 | 809 | 0.88 | 0.08 | 14.3 |
| D scaled EDITORS | 0.602 | 0.774 | 0.616 (24) | 0.421 | 0.755 | 1,172 | 0.75 | 0.21 | 38.8 |
| E checkpoint 250 | 0.659 | 0.687 (23) | 0.595 (19) | 0.549 | 0.839 | 860 | 0.54 | 0.13 | 16.9 |

EDITORS minus ordinary style, 24 pairs, seed 298:

- Full style −0.196, interval [−0.291, −0.081].
- First-200 style −0.050, interval [−0.169, +0.075].
- First-400 style −0.073, interval [−0.138, −0.009], 23 pairs.
- Perspective −0.077, interval [−0.167, +0.008].
- Topic coverage +0.009, interval [−0.080, +0.099].
- Words +364, interval [+231, +498].
- New digits +24.5, interval [+11.4, +46.8].

The full-draft style advantage over the matched ordinary adapter remains, and the first-400 interval is also below zero. The first-200 interval includes zero. The EDITORS drafts are much longer and introduce many more numbers that are absent from the title.

EDITORS minus checkpoint 250:

- Full style −0.057, interval [−0.179, +0.045].
- First-200 style +0.087, interval [+0.003, +0.187].
- Perspective −0.128, interval [−0.243, −0.020].
- Topic coverage −0.084, interval [−0.198, +0.031].
- Words +312, interval [+86, +527].
- New digits +22.0, interval [+7.7, +45.0].

The full-style difference versus checkpoint 250 includes zero. The opening is farther from the reference. Perspective is closer, and that interval is below zero. Topic coverage is lower on the mean. Citation-artifact rate is 0.21 against 0.13 for checkpoint 250.

This does not clear the historical promotion rule. The full-style interval is not entirely below zero, and the topic-coverage mean falls by more than 0.05. No adapter is promoted.

Deflation alone, using the new bases and no style adapter, is farther from the style reference than the pinned base: +0.187, interval [+0.030, +0.340]. Perspective moves closer: −0.141, interval [−0.273, −0.015]. The style effect is still not produced by the projection on its own.

Random-subspace style, all 24 titles: full style 0.617, first-200 0.883, first-400 0.689, perspective 0.385, topic 0.744, 1,036 words, citation-artifact rate 0.04, 15.2 new digits. Hooks fired on every generated token.

EDITORS minus random subspace, 24 pairs:

- Full style −0.014, interval [−0.084, +0.060].
- First-200 style −0.110, interval [−0.216, −0.008].
- First-400 style −0.073, interval [−0.121, −0.028].
- Perspective +0.036, interval [−0.058, +0.124].
- Words +136, interval [−48, +315].
- New digits +23.6, interval [+10.1, +46.5].

Random subspace minus ordinary style is −0.182 on full style, interval [−0.269, −0.096]. A projection of the same size, without the learned content basis, accounts for the full-draft style gap versus ordinary style. The learned basis is closer on the first 200 and first 400 words, and it adds many more numbers that are absent from the title.
