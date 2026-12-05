# Selection rule

Written before any new generation.

Screen on the 24 development title-only prompts. A candidate advances only if, against checkpoint 250:

- October full-draft style improves by at least 0.05 and the paired interval excludes zero. Lower is closer, so the candidate-minus-checkpoint mean is at most −0.05 and the high end is below zero.
- Perspective is not worse by more than 0.05 on the mean.
- First-200-word style is not a loss whose interval lies entirely above +0.05.
- Topic coverage does not fall by more than 0.05 on the mean.
- The citation-artifact rate does not rise by more than 0.10, and the sentence-final rate does not fall by more than 0.15. Those two guardrails are the existing EXP-20261118-001 thresholds.
- Source 8-gram overlap with the held-out article is reported. A rise larger than 0.10 in the mean count fails the copying guardrail.

Arm B is also compared with Arm A on the same prompts. That contrast isolates the instruction. It is not a second promotion rule.

Only a candidate that clears the development rule is generated on the 24 confirmation topics. If none clears it, checkpoint 250 stays and confirmation is not run. The final step-115 checkpoint is the only candidate from each arm. Intermediate snapshots are not promoted. The untouched test sample is not used. Thresholds stay as written here.
