# Critique-Post-Edit, 24-title development panel

No new Critique-Post-Edit training. The four adapters are the ones already saved:

| Arm | Adapter |
| --- | --- |
| Checkpoint 250 | `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` |
| Hybrid | `670641bdf9cc4c89da08f04cf3e6f59b03ca8e6fbda7485286c38357e970dced` |
| Ordinary PPO | `36d469830728b350fa4fbbabb1d1da0bfb042f4304880c52d90b7f971a868b12` |
| Refreshed hybrid | `3311072ccef36e8a9477f93f94a048cdc39301838a4d09b01711497ea10c4427` |

The first four development titles were reused from `experiments/EXP-20261125-011-cpe-screen/raw/generations.jsonl`. The other 80 drafts were generated in this run with the same contract: chat template, temperature 0.7, top-p 0.9, repetition penalty 1.15, maximum 2008 new tokens, seed from the frozen topic file. Scoring is October style and perspective, fixed-length style at 200 words, topic coverage, sentence-final completion, repetition, length, and counts of numbers that do not appear in the title. Paired differences are arm minus checkpoint 250. The bootstrap seed is 298. A negative style or perspective difference is closer to the reference profile.

## Means, n = 24

| Arm | Style | Fixed-200 style | Perspective | Topic | Completion | Words | New numbers | Repetition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.659 | 0.687 | 0.549 | 0.839 | 0.542 | 860.1 | 17.1 | 0 |
| Hybrid | 0.625 | 0.727 | 0.510 | 0.844 | 0.583 | 849.6 | 15.9 | 0 |
| Ordinary PPO | 0.608 | 0.712 | 0.538 | 0.851 | 0.417 | 874.9 | 17.2 | 0 |
| Refreshed hybrid | 0.627 | 0.723 | 0.484 | 0.899 | 0.583 | 747.8 | 13.6 | 0 |

Fixed-200 style skips drafts shorter than 200 words. Scored counts are 23, 22, 23, and 24.

## Paired intervals versus checkpoint 250

| Arm | Style difference | Perspective difference | Fixed-200 style |
| --- | --- | --- | --- |
| Hybrid | −0.034 [−0.167, +0.057] | −0.039 [−0.139, +0.062] | +0.040 [−0.018, +0.097], n = 21 |
| Ordinary PPO | −0.051 [−0.179, +0.041] | −0.010 [−0.095, +0.085] | +0.017 [−0.045, +0.077], n = 22 |
| Refreshed hybrid | −0.032 [−0.146, +0.051] | −0.064 [−0.184, +0.052] | +0.039 [−0.011, +0.088], n = 23 |

Every style and perspective interval includes zero. The hybrid median perspective difference is +0.002. The four-title screen, where hybrid perspective was 0.396 against checkpoint 250 at 0.510, does not persist as a paired improvement on the 24 titles. Full-article means for the trained arms are slightly closer on style, and the refreshed arm is the closest mean on perspective, but those mean shifts are not separated from zero. Openings are slightly farther for every trained arm. Topic differences also include zero. Repetition is zero on all 96 drafts. New numbers are a secondary observation, not a preservation score.

## Critic and off-policy ratio

The local critic is checkpoint 250 prompted for a 0–5 style score and one critique. It is not `PersonalAILab/GRM-Qwen2.5-14B-Instruct`, and it does not use the released P0815 rubric. The official default off-policy ratio, used when no editing-behavior probability is supplied, is `exp(log π)` on the prefix-masked revision tokens. This pilot did not measure those behavior probabilities. One on-policy sample per prompt makes the GRPO advantage equal to the sample's own score. These are mechanism limits of the recorded adapters, not a new training result.

## Candidate decision

Critique-Post-Edit does not earn a place in the future independent comparison. The 24-title panel reuses development titles, and no paired style or perspective interval excludes zero.
