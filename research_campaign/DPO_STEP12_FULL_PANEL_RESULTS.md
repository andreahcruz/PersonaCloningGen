# Replay step 12 on the full development panel

The deterministic replay’s step-12 adapter was scored on all 24 development titles. Eight drafts were reused from the trajectory run. The other 16 were generated with the same adapter, topic seeds, and locked contract. Checkpoint 250, the original 12-pair adapter, and replay step 24 are the comparators, reused from the same contract. This comparison is exploratory. Checkpoint 250 stays selected.

Lower style and perspective distances are closer to the October profile. A difference is the left arm minus the right arm.

| Arm | Full style | First 200 (n) | First 400 (n) | Perspective | Words | Sentence-final | Citations | Cap hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.659 | 0.687 (23) | 0.595 (19) | 0.549 | 860 | 0.542 | 0.125 | not flagged on the reused rows |
| Original DPO | 0.592 | 0.678 (23) | 0.585 (19) | 0.407 | 935 | 0.417 | 0.083 | not flagged on the reused rows |
| Replay step 12 | 0.565 | 0.689 (24) | 0.560 (18) | 0.411 | 891 | 0.292 | 0.375 | 7 of 24 |
| Replay step 24 | 0.576 | 0.691 (22) | 0.585 (19) | 0.446 | 1,021 | 0.333 | 0.125 | 9 of 24 |

Step 12 minus checkpoint 250:

- Full style: −0.094 [−0.221, −0.011]. The interval is on the closer side.
- Perspective: −0.138 [−0.242, −0.033]. The interval is on the closer side.
- First 200: −0.002 [−0.053, +0.047], n=23. Unresolved.
- First 400: −0.016 [−0.062, +0.027], n=16. Unresolved.
- Words: +31 [−203, +263]. Unresolved.
- Sentence-final: −0.250 [−0.500, 0.000]. Unresolved.
- Citations: +0.250 [0.000, +0.500]. Unresolved.
- Topic coverage, repetition, shared 8-grams, and new digits: intervals include zero.

Step 12 minus the original adapter: full style −0.026 [−0.113, +0.039] and perspective +0.004 [−0.080, +0.095] are unresolved. Citations are higher: +0.292 [+0.042, +0.542].

On these 24 titles, step 12 is closer than checkpoint 250 on full style and perspective, and it is not separated from the finished original adapter on those two distances. The citation rate is higher than the original adapter’s. Fixed-length style and length stay unresolved. The eight-title trajectory had left style unresolved and had a citation interval that excluded zero; the full panel changes that style conclusion and leaves the citation comparison with checkpoint 250 unresolved. Neither result selects a checkpoint.
