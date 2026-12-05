# Checkpoint selection

The rule was frozen before training. On the eight-prompt screen, the lowest combined style and perspective score is step 500 (0.607). Step 429 is 0.622, inside the 0.02 band, so the earlier checkpoint was sent to the 32-prompt confirmation. Epoch 3 did not win the screen, and the early-stop rule did not fire because the later points were not two consecutive regressions of 0.05 on both metrics together with a higher validation loss.

The 32-prompt confirmation does not prefer step 429 over checkpoint 250. Pooled style is +0.013 [−0.065, 0.102] and pooled perspective is +0.024 [−0.102, 0.148]. Neither primary metric improves by 0.05. The citation-artifact rate rises by 0.125 [0.031, 0.250]. Mean length falls by 167 words [−305, −41]. Five of the 32 drafts are under 200 words, so the first-200-word style comparison has 27 pairs and is −0.048 [−0.128, 0.026].

Checkpoint 250 remains the selected adapter. Step 429 is not promoted. The unused test sample was not generated.
