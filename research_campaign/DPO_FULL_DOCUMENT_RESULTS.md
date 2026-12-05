# Full-document results

Development panel, 24 titles, exploratory. Lower style and perspective distances are closer to the October reference. Paired intervals are 95 percent, seed 298, and the difference is the first arm minus the second. No adapter is promoted. Checkpoint 250 stays selected.

The full-document arm restores four authentic articles, adds 4,874 chosen completion tokens, and changes the chosen-to-rejected length ratio from 1.00 to 1.53, with one pair at 6.52. Those are changes in the supervised text, not a pure test of context handling. The matched control is the optimized 896-token arm, which uses the same loss code.

## Training fit

Both arms finished 24 steps. Every gradient was finite. Shared GPU memory stayed 0. Device total is 16,303 MiB.

| Arm | Peak allocated | Reserved | Device used | System RAM | Step time | Reference cache |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short 896 | 7,774 MiB | 9,616 | 11,133 | 20,334 | 73 s | 12.0 s |
| Full 5,137 | 12,586 MiB | 14,020 | 15,558 | 20,238 | 71 s | 9.1 s |

The full-arm allocation of 12,586 MiB is the first visit to `blog:236` (5,062 chosen completion tokens, 8.8 seconds). The second visit peaked at 9,151 MiB allocated, the same figure as the earlier backward smoke test, while the process kept 14,020 MiB reserved and 15,558 MiB on the device. Optimizer state is included. The card had about 745 MiB of device-counter headroom and did not fall back to shared memory. That is practical for this 12-pair recipe and tight for anything longer. A backward smoke test at 13.2 GiB would have understated the training reservation.

Short step 24 is `a6ce982d6503a2e2fc2d8cff0e3912542418b770107eaafce0d4dba772730c63`. Full step 24 is `f1a35dc537a4cc9af84e7f1161f6622f04148a78bc5efbc070392a72229d94f3`. Checkpoint 250's safetensors hash was unchanged after both arms.

## Means

| Arm | Full style | First 200 | First 400 | Perspective | Topic | Words | Sentence-final | Cap at 2,008 | Citations | Source 8-grams |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.659 | 0.687 | 0.595 | 0.549 | 0.839 | 860 | 13/24 | 6/24 | 0.125 | 0.208 |
| Original DPO | 0.592 | 0.678 | 0.585 | 0.407 | 0.820 | 935 | 10/24 | 7/24 | 0.083 | 0.083 |
| Replay step 12 | 0.565 | 0.689 | 0.560 | 0.411 | 0.826 | 891 | 7/24 | 7/24 | 0.375 | 0.083 |
| Replay step 24 | 0.576 | 0.691 | 0.585 | 0.446 | 0.855 | 1,021 | 8/24 | 9/24 | 0.125 | 0.083 |
| Optimized 896 step 12 | 0.614 | 0.684 | 0.585 | 0.477 | 0.806 | 789 | 6/24 | 4/24 | 0.208 | 0.083 |
| Optimized 896 step 24 | 0.579 | 0.687 | 0.601 | 0.445 | 0.812 | 1,038 | 8/24 | 8/24 | 0.292 | 0.083 |
| Full document step 12 | 0.622 | 0.693 | 0.596 | 0.529 | 0.817 | 1,011 | 8/24 | 7/24 | 0.083 | 0.083 |
| Full document step 24 | 0.611 | 0.707 | 0.639 | 0.486 | 0.794 | 879 | 9/24 | 5/24 | 0.167 | 0.083 |

First-400 means use only drafts long enough for that window, so the paired n is 13 to 19 rather than 24. Checkpoint 250 and the original DPO adapter did not store a stop reason; the cap counts are `generated_tokens >= 2008`. Repetition stays near zero on every arm. New-digit counts stay in the high teens. Source overlap is 2 of 24 drafts for every DPO arm and 5 of 24 for checkpoint 250. The overlap intervals include zero.

## What the intervals support

Optimized step 24 versus the eager replay step 24 is inside noise on every metric. The implementation change does not show up in these drafts. Detail is in `DPO_OPTIMIZED_SHORT_CONTEXT_CONTROL.md`.

Full-document step 24 versus optimized step 24:

| Metric | Difference | 95 percent interval |
| --- | ---: | --- |
| Full style | +0.031 | −0.004 to +0.066 |
| First 200 words | +0.021 | −0.017 to +0.057 |
| First 400 words | +0.032 | −0.034 to +0.094, n=17 |
| Perspective | +0.042 | −0.048 to +0.134 |
| Topic coverage | −0.018 | −0.072 to +0.035 |
| Words | −159 | −318 to −8 |
| Sentence-final | +0.042 | −0.167 to +0.250 |
| Citation artifact | −0.125 | −0.250 to 0 |
| Token cap | −0.125 | −0.292 to +0.042 |

The one interval that excludes zero is word count: the full-document step-24 drafts are shorter. Style, perspective, topic coverage, sentence-final completion, and citation artifacts do not separate. The point estimates for style and perspective are slightly farther from the reference than the short arm, not closer.

That length gap reverses at step 12. Full-document step 12 is 222 words longer than optimized step 12 (interval +36 to +415) and has 5.1 more new digit tokens (interval +0.5 to +9.9). Completion and style intervals at step 12 include zero. A length change that flips sign between step 12 and step 24 is not a stable completion effect.

Against checkpoint 250, optimized step 24 moves perspective closer by 0.104 (interval −0.183 to −0.031). Full-document step 24 moves it by 0.062 and the interval includes zero (−0.179 to +0.062). Full-article style versus checkpoint 250 is −0.048 (interval −0.171 to +0.035). The first-400-word distance versus checkpoint 250 is worse by 0.059 (interval +0.002 to +0.111, n=14). That subset is the drafts long enough to score, and it is the clearest negative style result in the table. Against the original DPO adapter, full-document step 24 is inside noise on style (+0.019, interval −0.061 to +0.077) and perspective (+0.079, interval −0.018 to +0.174).

Sentence-final punctuation is 13 of 24 at checkpoint 250, 9 of 24 for full-document step 24, and 8 of 24 for optimized step 24. Among drafts that did not hit the token cap, the counts are 13 of 18, 9 of 19, and 8 of 16. Stopping with an end-of-turn token is not the same thing as ending on a sentence. Full-document step 24 emitted an end-of-turn token on 19 of 24 drafts and still left 15 of those, plus the five capped drafts, short of the sentence-final rule.

## Reading

Full-document preference training did not improve style, perspective, or completion relative to the matched short-context run. The extra tokens changed exposure and, at step 24, draft length. They did not move the scored distances outside noise, except for that length difference and the step-12 digit count. The perspective movement that does separate from checkpoint 250 belongs to the short optimized arm and matches the earlier DPO pattern. It is not a gain from restoring the four long articles.
