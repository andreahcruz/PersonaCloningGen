# Scaling protocol

Written after the rejection-source comparison and before any larger training run.

The checkpoint-250 rejection adapter did not improve on the exploratory development screen. The larger run therefore keeps the base-model rejections. It does not mix rejection sources.

The 12 original articles stay in the set. Twenty additional train-only articles are appended in ledger order. That makes a 32-pair nested set. The optimizer still takes 24 steps, so the change is the number of unique pairs, not the number of updates. Beta, learning rate, initialization, reference policy, LoRA configuration, maximum length, and AdamW settings stay as in EXP-20261124-001.

Evaluation stays on the 24 development titles and is not a selection screen. Confirmation topics and the 32-topic test stay closed. A 64-pair run is not part of this training launch.
