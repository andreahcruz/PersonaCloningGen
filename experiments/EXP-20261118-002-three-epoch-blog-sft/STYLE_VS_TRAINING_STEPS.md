# Style versus training steps

Full-draft style distance on the eight-prompt screen. Lower is closer to the validation reference. Checkpoint 250 on these same eight prompts is 0.668. The one-epoch final checkpoint is 0.844 on this small screen.

| Step | Style |
| ---: | ---: |
| 100 | 0.710 |
| 200 | 0.888 |
| 215 | 0.896 |
| 300 | 0.708 |
| 400 | 0.689 |
| 429 | 0.712 |
| 500 | 0.662 |
| 600 | 0.757 |
| 644 | 0.787 |

Style is worst around the end of epoch 1, closest at step 500, and farther again at steps 600 and 644. The eight-prompt movement is noisy. On the 32-prompt suite, step 429 versus checkpoint 250 is +0.013 style [−0.065, 0.102]. Dear SaaStr is +0.074 [−0.046, 0.223]. Conventional essays are −0.049 [−0.139, 0.034]. The larger suite does not show a style gain.
