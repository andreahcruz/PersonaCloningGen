# Notes

Question: can a person review about 250 verifier-accepted social topics in a local batch, with style and topic decisions stored separately, before any new adapter is trained?

Held fixed: checkpoint 250 (`11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`), `social-label-v4`, `topic-verify-v1`, `content-class-v1.1`, the October 2026 evaluator, and the admitted splits. No prior experiment directory was edited.

What ran: seed 601 reused 100 of 103 prior accepts and generated 90 LinkedIn and 46 X accepts. The X draw ended at 86, so seed 602 generated 14 more X accepts from 27 draws. The candidate file has 150 LinkedIn and 100 X rows, SHA-256 `d5535a09b915fac400f31ec798b0b95800a587ceb551115e45ce15c7c32f437b`. Human suitability flags were cleared after assembly so a classifier pass is not stored as a human decision.

Warnings: no `human_decisions.jsonl` exists. Fourteen candidate families also contain an ordinary train blog. The keyword risk list is a review hint, not a label. Option C's 220-post token estimate is an 88% keep applied to this batch, not an approval count. Option D uses the prior class census and is not a training file.
