# Selection rule

Written before any new generation.

The measured task is title-only blog generation. Lower October distance is closer. Arm B is the perspective arm. Arm A is the matched title-to-article continuation. Checkpoint 250 is the reference.

Arm B advances to the 24 confirmation topics only if both contrasts hold on the 24 development topics:

- Against checkpoint 250, October perspective improves by at least 0.05 and the paired interval excludes zero. The candidate-minus-reference mean is at most −0.05 and the high end is below zero.
- Against Arm A, the same perspective rule holds. A gain that also appears in the matched continuation is not credited to the perspective questions.
- October style is not worse than checkpoint 250 by more than 0.05 on the mean.
- First-200-word style versus checkpoint 250 is not a loss whose interval lies entirely above +0.05.
- Topic coverage versus checkpoint 250 does not fall by more than 0.05 on the mean.
- The citation-artifact rate does not rise by more than 0.10, and the sentence-final rate does not fall by more than 0.15.
- Source 8-gram overlap with the held-out article does not rise by more than 0.10 in the mean count.

The final step is the only candidate. Intermediate snapshots are not scored for selection. A lower training loss is not a selection score. No adapter is promoted even if the confirmation later agrees. The untouched test sample is not used.
