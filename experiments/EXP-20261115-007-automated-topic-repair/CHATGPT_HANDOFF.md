# Handoff

Checkpoint 250 stays: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No training, no full-corpus label, no October 2026 change, no preference pairs.

`experiments/EXP-20261115-007-automated-topic-repair` replaces the plan to hand-label all 250 rows. Repair is limited to two attempts. Content failures are rejected and not rewritten. Unresolved topic failures are `ABSTAIN_UNCERTAIN`. Nothing is marked human-approved.

On 27 already audited cases, all 7 bad-content posts were rejected and none of the 7 bad original topics was accepted unchanged. Only 7 of 13 good topics were kept. One accepted rewrite still states the conclusion.

On the 250-row batch the pass accepted 169 rows, 33,389 supervised tokens: 114 LinkedIn and 55 X. One hundred thirty-one kept the original topic. Thirty-eight use an unaudited rewrite. Fifteen were content rejects, 8 were topic rejects, and 58 were abstained. That took 551 local model calls and about 56 minutes. It is a stricter filter than accepting every prior verifier pass. It is not a new precision measurement, and it is not clearance to train or to label the other train-owned social posts.

Read `KNOWN_CASE_RESULTS.md`, `BATCH_OUTCOMES.md`, and `SCALING_READINESS.md`.
