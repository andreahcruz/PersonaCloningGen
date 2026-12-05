# DPO dataset-sensitivity results

The development panel is the 24 exploratory titles. Confirmation topics and the 32-topic test were not scored. Checkpoint 250 stays selected. No adapter is promoted.

Two new 12-pair sets were trained with the original recipe and no new training seed. Their only intended difference is the preference data. The intervals below are paired across titles. They are not an estimate of how much a third dataset would move. Dataset A minus dataset B at step 24 is −0.045 [−0.171, +0.046] on full style, so the two new adapters are not separated from each other once title variation is included.

Lower style and perspective distances are closer to the October profile.

## Means

| Arm | Full style | First 200 (n) | First 400 (n) | Perspective | Words | Sentence-final | Citations | Cap hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.659 | 0.687 (23) | 0.595 (19) | 0.549 | 860 | 0.542 | 0.125 | reused rows |
| Original DPO | 0.592 | 0.678 (23) | 0.585 (19) | 0.407 | 935 | 0.417 | 0.083 | reused rows |
| Replay step 12 | 0.565 | 0.689 (24) | 0.560 (18) | 0.411 | 891 | 0.292 | 0.375 | 7 |
| Replay step 24 | 0.576 | 0.691 (22) | 0.585 (19) | 0.446 | 1,021 | 0.333 | 0.125 | 9 |
| Dataset A step 12 | 0.617 | 0.650 (23) | 0.610 (19) | 0.532 | 1,002 | 0.333 | 0.292 | 10 |
| Dataset A step 24 | 0.603 | 0.647 (24) | 0.572 (20) | 0.517 | 967 | 0.250 | 0.208 | 8 |
| Dataset B step 12 | 0.579 | 0.653 (23) | 0.577 (18) | 0.487 | 830 | 0.208 | 0.125 | 6 |
| Dataset B step 24 | 0.648 | 0.677 (23) | 0.636 (18) | 0.501 | 844 | 0.167 | 0.250 | 6 |

No draft was incomplete. Repetition stays near zero. Mean shared 8-gram counts are 0.208 for checkpoint 250 and 0.083 for every DPO arm. Topic coverage stays between 0.79 and 0.86.

## What reproduces

Replay step 12 and step 24 still have full-style intervals on the closer side of checkpoint 250: −0.094 [−0.221, −0.011] and −0.083 [−0.195, −0.008]. The original adapter’s interval is −0.067 [−0.121, −0.023]. Perspective favors the original adapter and replay step 12. Replay step 24 perspective remains unresolved.

Neither new dataset reproduces that full-style interval.

Dataset A step 24 minus checkpoint 250: full style −0.056 [−0.190, +0.029]. First 200, first 400, perspective, words, citations, topic coverage, and new digits are unresolved. Sentence-final is lower: −0.292 [−0.542, −0.042]. Against the original adapter, perspective is farther: +0.110 [+0.023, +0.206]. Full style against the original adapter is unresolved.

Dataset B step 24 minus checkpoint 250: full style −0.011 [−0.164, +0.145]. First 200, first 400, perspective, words, and citations are unresolved. Sentence-final is lower: −0.375 [−0.583, −0.167]. The step-12 mean is closer (0.579) than the step-24 mean (0.648), and the step-12 full-style interval still includes zero: −0.080 [−0.195, +0.003]. Extra steps on dataset B did not produce a style finding.

Dataset A step 12 also has more new digit values than checkpoint 250: +12.4 [+2.9, +22.6]. That difference is unresolved at step 24.

The full-article style movement of the original 12-pair run does not show up as an interval that excludes zero on either alternate 12-pair set. Completion is the secondary measure that moves in the same direction for both new step-24 adapters, and it moves down.
