# Handoff

Checkpoint 250 stays the selected adapter: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No training, no adapter edit, and no October 2026 evaluator change.

Admitted train is 10,841 documents (1,642 blogs, 458 LinkedIn, 8,741 X). The 10,832 figure drops nine shortest train X posts so the count divides by 16. Those nine stay train-owned. Ten ordinary blogs were missing from Design A (13,498 tokens). Two session roundups, `blog:2126` and `blog:2998`, stay out. Unused admitted social text is 158 LinkedIn posts and 8,047 X posts.

`content-class-v1` separates arguments, short observations, questions, and anecdotes from link pointers, promotions, job ads, and event listings. It does not use word count as a quality score. The labeler `social-label-v4` runs only on topic-eligible posts and stores a topic-only instruction.

On the development set, job ads, the signup post, the link pointer, and the quotation were rejected before the model. `linkedin-017` kept "founder duties after $2M funding," which does not reverse the CMO point and does not spell out the keep-versus-hand-off split. Two short X posts were still abstained.

The fresh sample, seed 401, 51 rows, was drawn after that freeze. 23 topics were accepted. Four are unsafe: a reversed growth comparison, a dropped "do not hire a strategist," a copied speaker-nomination proposal, and "maintaining ARR" for a cash-reserve post. Two advice posts were classed as job ads because they say "open role." Bulk labeling is not ready, and no social training file was written.

The only exact next corpus is 1,640 ordinary blogs and 2,095,071 supervised tokens. That file is smaller than Design A, is not divisible by 16, and does not add social diversity. Do not launch it.

Read `FRESH_VALIDATION.md` before any new labeler edit. A new edit needs a new disjoint sample.
