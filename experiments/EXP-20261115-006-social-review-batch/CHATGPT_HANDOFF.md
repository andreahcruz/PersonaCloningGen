# Handoff

Checkpoint 250 stays: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No training, no bulk label, no October 2026 change, no preference pairs.

The human-review batch is `experiments/EXP-20261115-006-social-review-batch`. It has 150 LinkedIn and 100 X verifier accepts, all admitted-train, 250 unique families, and no validation, test, or gold-family overlap. One hundred rows were reused from the prior audit. One hundred fifty were generated with the frozen labeler and verifier. Seed 602 added the last 14 X accepts after the first X draw ran out. Candidate SHA-256 is `d5535a09b915fac400f31ec798b0b95800a587ceb551115e45ce15c7c32f437b`. Supervised tokens in the batch are 42,377.

No row is human-approved. Start `review_server.py` and open `http://127.0.0.1:8765`. Read `REVIEW_BATCH.md` before the JSON. About four hours at one minute per row.

If a later review keeps about 220 of these rows, they add about 37,000 social tokens beside 1,640 blogs. That is under 2% of the file and about one-third of the social tokens already in checkpoint 250. It is too small for a meaningful new style-focused candidate. The larger same-class pool is 423 LinkedIn posts and 1,231 X arguments, questions, and anecdotes, about 226,000 social tokens, and it still needs this same review before anyone trains on it. Short X observations stay out of that pool.

Verified topics can later pair the original post with a generated post on the same topic prompt. That work is described in `PREFERENCE_LEARNING_NOTE.md` and was not started.
