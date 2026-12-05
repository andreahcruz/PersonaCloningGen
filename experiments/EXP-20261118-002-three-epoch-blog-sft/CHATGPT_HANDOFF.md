# Handoff

1. The one-epoch run looked undertrained only at the start. Step 50 was worse on style. By step 215 the differences versus checkpoint 250 included no change. It was not sustained deterioration, so the three-epoch run proceeded.

2. Validation loss on 16 held-out articles improved from 2.140 at step 100 to 2.055 at step 429, then rose to about 2.071 by step 644. Training loss kept falling, from 2.228 in the first 100 steps to 1.786 over steps 430–644.

3. Additional epochs did not improve authorial style on the 32-prompt suite. Step 429 is +0.013 style [−0.065, 0.102] versus checkpoint 250.

4. Authorial perspective did not improve on that suite. Step 429 is +0.024 [−0.102, 0.148]. The eight-prompt screen looked better around steps 429 and 500, and that did not hold up on the larger set.

5. Validation loss was lowest at step 429. The eight-prompt combined score was lowest at step 500, with step 429 inside 0.02, so step 429 was the confirmation checkpoint. On the 32-prompt rule, neither is a winner.

6. The screen got worse after step 500. Steps 600 and 644 are farther on style and perspective than step 500, and validation loss is higher than at step 429. The run still finished 644 steps because the early-stop rule required two consecutive joint regressions.

7. Step 429 increased citation artifacts by 0.125 [0.031, 0.250] and shortened drafts by 167 words. Source 8-gram counts rose by 0.38 [0.000, 0.906], smaller than the one-epoch checkpoint's increase.

8. Step 429 is not better than checkpoint 250 or than the one-epoch step 215 on held-out style and perspective. The one-epoch checkpoint remains a small, uncertain movement with more source copying. Checkpoint 250 is the better of the three on the confirmation suite.

9. There is no convincing evidence to prefer the longer-trained model.

10. Checkpoint 250 should remain selected. Do not promote `bf5e7cc31760da17dbb1b09a47611a2a6eb369d42ff45eebbe96c80f8adc6d26` or the terminal step-644 adapter `836bd8da4814f1f98b5add00676caecd91e76062b497d6163d7957fde58dfa38`.
