# Termination style and perspective

Lower style and perspective scores are closer to the reference profile. The predeclared descriptive line is a mean deterioration of no more than +0.05 against the original DPO adapter. It is not a noninferiority test. Meeting it would not authorize promotion. The development panel is 24 titles. Paired intervals use seed 298. Confirmation rows were not scored.

## Means

| Arm | Full style | First 200 | First 400 | Perspective | Topic | Words | Sentence-final | Cap | End-of-turn stop | Citations | Source 8-grams |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.659 | 0.687 | 0.595 | 0.549 | 0.839 | 860 | 13/24 | 6/24 | 18/24 | 0.125 | 0.208 |
| Original DPO | 0.592 | 0.678 | 0.585 | 0.407 | 0.820 | 935 | 10/24 | 7/24 | 17/24 | 0.083 | 0.083 |
| Termination step 12 | 0.581 | 0.629 | 0.572 | 0.495 | 0.818 | 872 | 12/24 | 6/24 | 18/24 | 0.083 | 0.083 |
| Termination step 24 | 0.631 | 0.674 | 0.593 | 0.517 | 0.803 | 691 | 14/24 | 4/24 | 20/24 | 0.125 | 0.083 |

First-400 uses only drafts of at least 400 words, so its sample is 11 at step 24 and 16 at step 12. Repetition stays near zero on every arm. New-digit counts are 16.9, 17.7, 17.8, and 12.3.

## Step 24 minus original DPO

- Full style: +0.039 [-0.050, +0.119]. The mean is inside the +0.05 line. The interval includes zero.
- First 200 words, n=22: -0.016 [-0.093, +0.052].
- First 400 words, n=11: +0.014 [-0.047, +0.069].
- Perspective: +0.110 [-0.003, +0.228]. The mean is past the +0.05 line. The interval includes zero by a small margin. The descriptive preservation criterion fails.
- Words: -244 [-454, -46]. The interval excludes zero. Drafts are shorter.
- Sentence-final: +0.167 [-0.125, +0.458]. Descriptive only.
- Citations: +0.042 [-0.083, +0.167].
- Topic coverage: -0.017 [-0.082, +0.048].
- Source overlap: 0.

## Step 12 minus original DPO

Full style is -0.010 [-0.094, +0.084], inside the line. Perspective is +0.088 [-0.054, +0.287], also past +0.05 on the mean. Word count is -63 [-254, +139] and includes zero.

## Against checkpoint 250

Step 24 style is -0.028 [-0.157, +0.074] and perspective is -0.031 [-0.145, +0.087]. Both intervals include zero. Step 24 does not improve on checkpoint 250. Word count is -169 [-384, +33].

## Decision

Style at step 24 meets the descriptive line. Perspective does not, at step 12 or step 24. Checkpoint 250 stays selected. No adapter is promoted. No further termination, incoherence, or mixed-preference run is started from this result. Sentence-final counts and the extra end-of-turn stops are not a completion result. The failed Qwen judge was not applied to these drafts.
