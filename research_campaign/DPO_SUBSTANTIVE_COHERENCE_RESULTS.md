# Substantive coherence audit

The October sentence-final metric is unchanged and is reported as a description. The Qwen judgments are the attempt to separate unfinished thoughts from stylistic fragments. The validity audit failed, so these counts are not a training gate. They are recorded because the disagreement itself is the result.

A draft is counted as unfinished when the judge sets `clearly_interrupted_sentence` or `unresolved_substantive_argument`. Token-cap counts come from `generated_tokens >= 2008`, not from the judge.

| Arm | Unfinished | Interrupted sentence | Unresolved argument | Called a fragment | Called complete | Sentence-final | Token cap | Punctuation disagrees with unfinished |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmodified Llama | 4 | 0 | 4 | 0 | 20 | 13 | 0 | 11 |
| Checkpoint 250 | 17 | 8 | 15 | 15 | 2 | 13 | 6 | 8 |
| Original DPO | 20 | 10 | 18 | 13 | 3 | 10 | 7 | 8 |
| Optimized 896 step 24 | 21 | 9 | 21 | 16 | 2 | 8 | 8 | 9 |
| Full-document step 24 | 19 | 9 | 19 | 19 | 1 | 9 | 5 | 12 |
| Content-matched step 24 | 20 | 6 | 19 | 15 | 2 | 8 | 4 | 6 |
| Direct DPO step 24 | 3 | 0 | 3 | 1 | 20 | 9 | 0 | 16 |

No arm was flagged for contradictory reasoning or disorganized progression. Redundant continuation was flagged on 0 base and direct drafts and on 1 to 4 drafts in the checkpoint-250 family.

## Punctuation is not the same judgment

Checkpoint 250 and unmodified Llama both end on a sentence-final mark 13 times out of 24. The judge calls 17 checkpoint-250 drafts unfinished and 4 base drafts unfinished. Sentence-final punctuation does not track the automatic substantive label. On the direct-DPO arm the two disagree on 16 of 24 drafts: the judge calls 20 complete while only 9 are sentence-final. Those drafts are short conventional paragraphs that stop without the author's punctuation habits.

Original DPO has three more unfinished judgments than checkpoint 250, 20 versus 17. That meets the numeric exploratory threshold written down before the audit. It does not meet the validity rule. The same judge called an authentic train-article ending unresolved. The extra three counts sit on adapters whose drafts the judge also calls fragments 13 to 19 times. The gap is not credible evidence of a termination defect that premature-stop preferences would fix. It is consistent with the judge treating this author's closers as incomplete.

Full-document DPO does not reduce the unfinished count relative to the short optimized arm, 19 versus 21. Content-matched DPO is 20. None of the checkpoint-250 descendants separates from the others by more than the noise of an invalid instrument.

## Decision

Targeted completion training was not run. The predefined condition required a usable judge and a credible unfinished-draft gap. The judge failed the authentic-ending check. Launching the second training run would have optimized against that error.
