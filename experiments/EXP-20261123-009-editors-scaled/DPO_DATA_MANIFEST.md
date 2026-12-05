# DPO data manifest

No preference pairs were written in this session, and no DPO trainer was run. The GPU was occupied by the scaled EDITORS evaluation.

Eligible chosen articles: 1,637 train-split Jason Lemkin documents after removing the 80 development, confirmation, and held-out blog ids. Guest posts are not added by this count. The 24 development titles and the 32-topic test are not training pairs.

Construction rule, not yet executed:

- Chosen: the authentic train article.
- Rejected: a base-model article, or a separate checkpoint-250 article, for the same title. Those two rejected sources stay in separate pair files.
- Length is recorded for both sides. A large length gap is reported. It does not by itself delete the pair.
- Semantic difference is measured later. It is not a reason to require the two sides to state the same facts.
- Initialization, the frozen reference policy, checkpoint 250, and a matched continued-SFT control are still required before any training step.

The earlier pair files in EXP-20261115-008 and EXP-20261117-003 stay unused.
