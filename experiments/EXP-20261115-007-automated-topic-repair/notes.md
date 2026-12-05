# Notes

Question: can a bounded repair loop remove the bad topic pairs found in the audit without a person accepting each row, and without letting unchecked rewrites into a training set?

Held fixed: checkpoint 250 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, `content-class-v1.1`, `social-label-v4`, the `topic-verify-v1` prompt, the October 2026 evaluator, and the 250-row candidate file. No earlier experiment directory was edited.

What ran: 27 audited cases, then all 250 review candidates. Repair used local `qwen2.5:32b`. Verification used local `qwen2.5:14b` and the frozen prompt. Deterministic checks add content-type and answer-copy filters. Maximum two repairs. Temperature 0.

Known-case result: 7 of 7 bad-content rows rejected with no repair. 0 of 7 bad original topics accepted unchanged. 7 of 13 good topics kept. 60 model calls, 432 seconds.

Batch result: 169 `AUTO_ACCEPT` (131 unchanged, 38 rewritten), 15 content rejects, 8 topic rejects, 58 abstentions. 33,389 accepted supervised tokens. 551 model calls, 3,344 seconds. No human approval was written.

Warnings: rewritten topics have no audit label. The 14B verifier and the 32B generator can still fail in related ways. The 92% audit figure is not updated. The full social corpus was not labeled. No training file was written.
