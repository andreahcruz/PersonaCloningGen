# Full-length EDITORS screen

Development titles only. Twenty-four `p0` titles. Chat template, title instruction, temperature 0.7, top_p 0.9, repetition penalty 1.15, up to 2008 new tokens. The historical promotion rule was not applied. No adapter is promoted. Checkpoint 250 was loaded read-only.

The three EXP-007 adapters were loaded and not rewritten. Their hashes still match the recorded values. Deflation hooks fired on every generated token for the two deflation arms: 1,401,024 calls on the deflation-only arm and 1,500,768 calls on the EDITORS arm, equal to generated tokens times 96 modules.

Lower style and perspective distances are closer to the October reference.

| Arm | Full style | First 200 | First 400 | Perspective | Topic | Words | Sentence-final | Citation artifacts | Source 8-grams | New digits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A pinned base | 1.810 | 1.703 (24) | 1.335 (18) | 0.722 | 0.832 | 465 | 0.54 | 0.04 | 0.08 | 5.2 |
| B deflation only | 1.933 | 1.861 (24) | 1.483 (17) | 0.730 | 0.877 | 462 | 0.33 | 0.13 | 0.13 | 5.0 |
| C ordinary style | 1.259 | 1.526 (23) | 1.047 (18) | 0.595 | 0.776 | 493 | 0.92 | 0.04 | 0.00 | 10.3 |
| D EDITORS | 1.040 | 1.299 (24) | 0.920 (19) | 0.506 | 0.808 | 512 | 0.96 | 0.00 | 0.04 | 10.4 |
| E checkpoint 250 | 0.659 | 0.687 (23) | 0.595 (19) | 0.549 | 0.839 | 860 | 0.54 | 0.13 | 0.21 | 16.9 |

First-200 and first-400 counts are the drafts long enough for that prefix. Paired intervals use seed 298. A difference is the left arm minus the right arm.

EDITORS minus ordinary style, the primary contrast:

- Full style −0.219, interval [−0.360, −0.071], 24 pairs. The interval is below zero.
- First-200 style −0.209, interval [−0.398, −0.026], 23 pairs.
- First-400 style −0.183, interval [−0.329, −0.036], 14 pairs.
- Perspective −0.088, interval [−0.189, +0.010], 24 pairs. The interval includes zero.
- Topic coverage +0.032, interval [−0.048, +0.115].
- Words +19, interval [−65, +107].
- Repetition and source overlap differences are near zero.
- New digits +0.08, interval [−3.08, +3.00].

EDITORS minus checkpoint 250:

- Full style +0.381, interval [+0.219, +0.522]. Checkpoint 250 remains closer.
- First-200 style +0.611, interval [+0.436, +0.797].
- Perspective −0.042, interval [−0.154, +0.068].
- Topic coverage −0.031, interval [−0.121, +0.057].
- Words −349, interval [−551, −146].
- New digits −6.5, interval [−11.4, −1.7]. Checkpoint 250 introduces more numbers that are absent from the title.

Ordinary style minus checkpoint 250 has the same direction on full style, with a larger gap: +0.600, interval [+0.424, +0.777].

This is a development observation on the existing 30-step adapters. It is not a confirmed improvement and it does not clear the historical promotion rule against checkpoint 250. The style movement versus the matched ordinary adapter is large enough to justify a larger training run.
