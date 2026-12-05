# Handoff

Checkpoint 250 stays: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No training, no bulk label, no October 2026 change.

Admitted train is still 1,642 blogs, 458 LinkedIn posts, and 8,741 X posts. The nine-post batch remainder was not dropped.

`content-class-v1.1` no longer treats the bare phrase "open role" as a job ad. The two advice posts are arguments again. Real hiring posts stay job ads.

`topic-verify-v1` is a separate pass on `qwen2.5:32b`. It is not ground truth. On the development pairs it rejected the slower-versus-faster topic, the dropped strategist negation, and the cash-versus-ARR topic. It still accepted the copied VC-nomination proposal. It also rejected one fair growth-rate topic after the prompt was tightened. The prompt was not edited again.

The fresh sample, seed 501, is 70 LinkedIn and 70 X posts. The verifier accepted 103 topics. The audit kept 95. Eight were an event listing, a job pitch, quotations, link titles, or a copied punch line. Observed precision is 92%, under the 95% bar. No accepted topic in that audit reversed a stance. Bulk labeling is not ready.

The fallback is a person reviewing about 250 verifier-accepted rows, mostly LinkedIn arguments and X arguments, and keeping roughly 220. That batch is not collected yet. The blog pool remains 1,640 articles and 2,095,071 supervised tokens.

Read `FRESH_LABEL_VALIDATION.md` before changing the verifier. A new prompt needs a new sample.
