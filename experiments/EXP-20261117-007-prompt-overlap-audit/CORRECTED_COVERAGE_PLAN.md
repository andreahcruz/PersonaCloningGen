# Corrected coverage plan

No training run was started. Checkpoint 250 and the experimental adapter `eff78847eb2caa91bce42ce5fdb10681323ce17f3545410c5a945d521d34ef8c` were not modified. Historical manifests, split files, and the October benchmark were not modified.

The corrected rule is implemented in `config/audit_overlap.py`. A blog flagged only for title overlap is recoverable when all of the following hold:

- Every shared 12-word span is a span of the publication title.
- Authorship is an ordinary source record.
- Ownership is a single train, validation, or test family.
- No gold-family, third-party, quarantine, unresolved-ownership, incompleteness, or session-roundup reason applies.
- The body is not a 0.80 word-trigram near-duplicate of a longer recovered body.

The target stays the authentic body, including a leading title line. `canonical()` accepted all 434 recovered articles: the original title remains the instruction topic, the response is the body, labels before the assistant span stay masked, the last supervised token is `<|eot_id|>`, and every sequence is between 196 and 3,824 tokens.

If a later run used the same visit rates as EXP-20261117-006, these 434 blogs would add:

- 434 complete-article examples
- 430 openings
- 430 continuations

Four articles have no natural opening and continuation boundary: `blog:1395`, `blog:2151`, `blog:2195`, and `blog:2270`. They would still contribute one complete article each.

The additional complete-article supervision is 285,100 tokens, about 10 percent of the 2,730,967 complete-article tokens already used. The source list and hashes are `RECOVERABLE_BLOGS.jsonl`, SHA-256 `4ca5b3f3d21d70b8b5c2d415b295ad1f3adae5b25f70f9692e1765d7f018ef7c`.

Do not start that run from this audit. The recovered articles are real, and they were left out for a rule that does not match the defect it was meant to catch. They are also mostly more Dear SaaStr answers, a format already represented by 229 trained posts. The next evidence to collect is an independent evaluation of the adapter that already trained, not another fine-tune.
