# Topic-adherence result

Step 735 remains the social adapter. The new checkpoints were not installed. Pass 2 was not trained.

The acceptance rules in `ACCEPTANCE_PROTOCOL.md` were written before training and were not changed after the drafts were scored. Topic codes are one development reading. They are not an independent human evaluation and they are not a model judge.

## What was trained

114 preference pairs were built from posts that had been read and that support the paraphrased question. All 114 fit in 2,048 tokens and all 114 were trained. The schedule is `INTERLEAVED_PREFERENCE_SCHEDULE.csv`.

| | X | LinkedIn |
| --- | ---: | ---: |
| Pairs | 80 | 34 |

| Category | Pairs | Meaning |
| --- | ---: | --- |
| A | 32 | Neighboring topic |
| B | 16 | Title or headline, length-capped |
| C | 31 | Promotion the instruction did not request |
| D | 32 | Same topic, different point |
| E | 0 | Not constructed |
| F | 3 | Repeated opening at the original length |

Category E was not constructed. The eligible posts did not supply a reliable pair of contradictory author positions without inventing a stance.

On the 95 main pairs the median absolute character gap is 2 and the median character ratio is 1.01. Rejected answers are shorter in 38.9 percent, longer in 36.8 percent, and the same length in 24.2 percent. Both sides meet the platform limit in every pair.

The run started from step 735, used step 735 as the frozen reference, and used a fresh optimizer. Beta 0.1. Learning rate 2e-7, half the earlier DPO rate, chosen before the run. One coverage pass. Checkpoints at steps 28, 57, 86, and 114. Loss started at 0.693 and ended at 0.672. The preference margin was not treated as evidence of better writing. Peak memory was 14,258 MiB. The pass took 1.83 minutes of optimizer time after the reference pass. Chosen-answer tokens were 8,731 and rejected-answer tokens were 9,306. There were 114 unique chosen source families.

## Screen

A checkpoint stayed in the screen only if all four X drafts finished and all four were inside 280 characters.

| Checkpoint | X finished | X inside 280 | Sent to the full panels |
| --- | ---: | ---: | --- |
| step 28 | 3/4 | 4/4 | no |
| step 57 | 4/4 | 4/4 | no |
| step 86 | 4/4 | 4/4 | yes |
| step 114 | 3/4 | 3/4 | no |

On the concealed reading, step 86 had two direct X drafts and step 57 had one. Step 86 was the only checkpoint scored on the full panels.

## Full panels

Joint success means finished, inside the platform limit, and a direct answer.

| Panel | Writer | Direct | Finished | In limit | Joint |
| --- | --- | ---: | ---: | ---: | ---: |
| A X | step 735 | 4/10 | 10/10 | 10/10 | 4/10 |
| A X | step 86 | 5/10 | 9/10 | 9/10 | 5/10 |
| A LinkedIn | step 735 | 8/10 | 7/10 | 9/10 | 6/10 |
| A LinkedIn | step 86 | 7/10 | 6/10 | 9/10 | 4/10 |
| B X | step 735 | 6/14 | 14/14 | 14/14 | 6/14 |
| B X | step 86 | 7/14 | 13/14 | 13/14 | 6/14 |
| B LinkedIn | step 735 | 11/14 | 10/14 | 14/14 | 9/14 |
| B LinkedIn | step 86 | 10/14 | 9/14 | 14/14 | 7/14 |

Panel A is the old confirmation set. Panel B is the fresh set, including the four extra seeds. On the ten primary Panel B X requests, direct answers stayed 4/10.

The hiring X draft is still the title “10 Mis-Hires…”. The large-buyer X draft is still about buying a startup. The product-market-fit X draft is still an installation anecdote, and it grew to 313 characters, so X completion and the 280-character limit both fell from 10/10 to 9/10. The scaling X draft did become a direct answer. That is the one confirmation gain.

LinkedIn joint success fell on both panels. The practical X target of 7/10 direct was not met, and the fresh panel did not show a gain on the ten primary requests.

All-draft style distance moved by less than 0.05 on every medium. Panel A X went from 0.654 to 0.637. Panel A LinkedIn went from 0.591 to 0.610. Repetition ratios stayed near zero. The efficiency LinkedIn draft still names the question and stops. One X metrics draft treats falling gross margin as efficiency. No separate fact checker was run.

## Selection

No checkpoint met the registered rules. Step 735 stays. Another ordinary-writing training run is not justified and is not authorized. The route in DEC-046 is unchanged.
