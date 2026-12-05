# Handoff

Checkpoint 250 stays: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Do not start another training run from this result.

`experiments/EXP-20261116-001-raw-text-style-transfer` showed that the non-instruct Llama 3.1 8B base was available and that its blog-only style LoRA transferred onto the pinned instruct model. That transfer was valid. Style distance versus checkpoint 250 was farther (+0.368, interval excluding zero). Instruction following held.

`experiments/EXP-20261116-002-mixed-format-style` then trained one fresh mixed-format adapter on the same base, loss, LoRA, and transfer method. The frozen plan has 1,637 blogs, 427 LinkedIn posts, and 1,210 X posts. Blogs are half the visits and 91.7 percent of supervised tokens. The completed adapter is `e00835515d8e56a3a79c78e7e1a930d7936bac80028178f2c11b208e0fabd1ad`. Three RAM stops were resumed without repeating tokens; the last segment dipped to 102.5 MiB once and still finished step 205. Transfer passed. October 2026, retrieval off, puts mixed-format style +0.502 farther than checkpoint 250, interval [+0.446, +0.554], and +0.134 farther than the blog-only adapter. X style alone moved closer to checkpoint 250. Task adherence rose slightly, and copy failures stayed at zero. The first-100-word diagnostic agrees with the loss versus checkpoint 250.

Existing social topics are inventoried, not regenerated: 103 audited suitable, 77 original automatic accepts, 25 unaudited rewrites, 47 rejected or uncertain, 17 known invalid. The 205-row candidate file keeps the first three tiers and flags the automatic tiers as noisy. The 92 percent audit precision is not proof that every accept is correct.

The next experiment most likely to improve author fidelity is a new topic-conditioned SFT on that candidate file, scored against checkpoint 250. It is described in `TOPIC_SFT_DESIGN.md` and is not authorized. Preference optimization still lacks usable pairs. Read `notes.md`.
