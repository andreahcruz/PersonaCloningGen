# RAFT pilot

`EXP-20261125-005-raft-pilot` is an adapted retrieval-augmented fine-tune. Each example has one train-only oracle sentence and two other train sentences as distractors. The supervised answer is the oracle sentence. This is not a published RAFT dataset, and it does not use the rejected `raft_pilot_sample.json`.

The adapter is `0d66046113275770636ac81d5636238d8dd314dcb1d4e0520def1d45e9cc721a`, trained for 30 steps at learning rate 5e-6 from a saved copy of checkpoint 250. The first gradient norm was 6.83 and the watched-weight L1 change was 0.278. Checkpoint 250's hash stayed `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Peak allocated memory was 8,459.2 MiB.

On eight held-out train questions, oracle-word overlap is 0.825 for the pilot and 0.696 for checkpoint 250. Distractor-word overlap is 0.013 and 0.191. The number-in-output rate is 1.0 and 0.875, but the number is already in the question, so that rate is a weak evidence check. These are evidence-use measurements on eight train questions. They are not style scores and are not compared with full-article checkpoint 250 drafts.
