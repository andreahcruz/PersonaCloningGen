# Handoff

Checkpoint 250 stays `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No generator and no discriminator was trained. EXP-20261117-002 was not modified.

The corrected checker rescores the saved 150 as 17 content-ok, 77 warnings, and 56 hard failures. The old counts were 15, 104, and 31. `$200k` now matches `$200,000`. Added `$4` and dropped `$400m` / `20%` still fail. Eight of the 43 capitalization-only pairs fail a real figure, year, or name check. `blog-022` is marked content-ok while dropping the name Chris.

The 20-passage pilot, same sources, new instructions, one correction: 1 content-ok, 13 warnings, 6 hard failures. Mean shared run 7.9 versus 11.0 on the old rewrites of these passages. “However” remains in 9 drafts. Llama 3.2 on four passages also misses content, and it uses “However” once.

Stop neutral-rewrite contrastive learning. The negatives are still separable by rewriter habits, and the content is not stable enough for a general style contrast.
