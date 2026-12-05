# Final comparison

All differences are the named adapter minus checkpoint 250 on the same 32 validation prompts. Negative style or perspective is closer to the author. The one-epoch numbers match the earlier experiment because those generations were reused.

| Comparison | Style | Perspective | Citation rate | Source 8-gram count | Words |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-epoch step 215 | −0.008 [−0.080, 0.073] | −0.024 [−0.115, 0.069] | +0.094 [−0.063, 0.250] | +0.75 [0.125, 1.563] | +122 [−20, 266] |
| Three-epoch step 429 | +0.013 [−0.065, 0.102] | +0.024 [−0.102, 0.148] | +0.125 [0.031, 0.250] | +0.38 [0.000, 0.906] | −167 [−305, −41] |

Checkpoint 250 remains closer, or at least not reliably farther, on both primary metrics. Step 429 writes shorter drafts, with a citation-artifact increase whose interval is above zero. The one-epoch checkpoint copies more prompted Dear SaaStr 8-grams and also fails the improvement rule.

The base Llama 3.1 Instruct model was not regenerated. No saved comparison on these prompts shows it ahead of checkpoint 250, and this run did not spend another baseline generation. The eight-prompt screen did show step 500 close to checkpoint 250 on style (0.662 versus 0.668) and closer on perspective (0.552 versus 0.691). That screen has eight prompts. It was not confirmed on the 32, because the frozen rule sent step 429, the earlier near-tie, to that suite.
