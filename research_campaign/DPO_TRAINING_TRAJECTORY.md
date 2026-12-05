# DPO training trajectory

The eight titles were frozen before generation: `development:00` through `development:07` (`blog:1000`, `blog:1011`, `blog:1015`, `blog:1021`, `blog:1030`, `blog:1037`, `blog:1039`, `blog:1047`). Steps 6, 12, 18, and 24 are states of one 24-step run at the constant learning rate 5e-6. Seeds 299 and 301 match at every step, so the second trajectory is the same trajectory. Comparisons below use seed 299 and apply to both. They are exploratory. They do not select a checkpoint.

Lower style and perspective distances are closer to the October profile. Differences are the checkpoint minus checkpoint 250.

## Means on the eight titles

| State | Full style | First 200 | First 400 (n) | Perspective | Words | Sentence-final | Citations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.585 | 0.679 | 0.585 (8) | 0.544 | 987 | 0.500 | 0.000 |
| Original DPO | 0.568 | 0.655 | 0.575 (7) | 0.395 | 1,127 | 0.500 | 0.000 |
| Step 6 | 0.612 | 0.674 | 0.616 (7) | 0.533 | 871 | 0.625 | 0.125 |
| Step 12 | 0.558 | 0.689 | 0.558 (7) | 0.325 | 991 | 0.250 | 0.375 |
| Step 18 | 0.629 | 0.728 | 0.626 (7) | 0.491 | 807 | 0.125 | 0.125 |
| Step 24 | 0.601 | 0.656 | 0.536 (6) | 0.568 | 1,091 | 0.500 | 0.125 |

Repetition stays at or next to zero. Shared 8-gram counts on this subset are zero for every state. Topic coverage stays between 0.92 and 0.99. New-digit counts move from 15 at step 6 to 23 at step 24, without a paired interval that this note treats as a selection result.

## Paired differences versus checkpoint 250

Full style:

- Step 6: +0.027 [−0.007, +0.068]. Unresolved.
- Step 12: −0.026 [−0.081, +0.029]. Unresolved.
- Step 18: +0.044 [+0.008, +0.083]. The interval is on the farther side.
- Step 24: +0.016 [−0.024, +0.058]. Unresolved.

Perspective:

- Step 6: −0.012 [−0.077, +0.058]. Unresolved.
- Step 12: −0.219 [−0.299, −0.140]. The interval is on the closer side.
- Step 18: −0.053 [−0.190, +0.098]. Unresolved.
- Step 24: +0.024 [−0.070, +0.132]. Unresolved.

First-200 and first-400 intervals all include zero. Eligible first-400 counts are 6 or 7. Words: step 6 −116 [−402, +188], step 12 +4 [−224, +247], step 18 −181 [−373, +16], step 24 +104 [−238, +454]. All four include zero.

Sentence-final at step 18 is −0.375 [−0.750, −0.125]. Citation artifacts at step 12 are +0.375 [+0.125, +0.750]. Those two intervals exclude zero on eight titles. They are secondary and exploratory. On the full 24-title panel, the step-24 citation and completion intervals include zero.

## Reading the path

Style does not improve steadily. The closest full-style mean on these eight titles is step 12. Step 18 is farther than checkpoint 250, with an interval that excludes zero. Step 24 on these eight titles does not reproduce the full-panel result, where step 24 is closer on full style by −0.083 [−0.195, −0.008]. The eight-title sign and the 24-title sign disagree. That is a reason to leave every intermediate comparison exploratory.

Perspective moves on its own schedule. It is closest at step 12, where the interval excludes zero, and is no longer closer at step 24. Additional optimizer steps are not a monotone gain on either distance.

Length is not a function of step count. The shortest mean is step 18 (807 words) and the longest is step 24 (1,091). The preference margin in training does keep rising through step 24, more slowly after step 12, because rejected log probability falls. That training margin is not the same thing as the development style distance, and the style distance on this subset does not follow it.

Both seeds behave the same way because they are the same weights. Checkpoint 250 remains selected.
