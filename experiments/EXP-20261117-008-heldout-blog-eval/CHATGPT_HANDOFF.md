# Handoff

Checkpoint 250, `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, stays the blog adapter. The experimental all-blog adapter, `eff78847eb2caa91bce42ce5fdb10681323ce17f3545410c5a945d521d34ef8c`, was not better on a 80-prompt holdout drawn from blogs neither model was fine-tuned on.

Of 434 recovered blogs, 433 had no training id, family, hash, or confirmed near-duplicate. `blog:1215` was quarantined at cosine 0.796. The frozen sample is 40 Dear SaaStr and 40 conventional titles, 80 families. Generation used temperature 0.7, top-p 0.9, repetition penalty 1.15, and 2,008 new tokens. It took about 89 minutes. The sample hash is `302b354726026297d7b8ea1e6de5a34aff598feff70a6300d5f7b6e12c668e9c`.

Pooled full-draft style, all-blog minus checkpoint 250, is +0.034 [−0.045, 0.125]. Perspective is +0.043 [−0.040, 0.126]. The conventional sentence-final gain is +0.25 [0.075, 0.425]. Fabricated tweet or `t.co` strings appear in both adapters, and every one of those strings is missing from the prompted article. The all-blog adapter is not the worse citation writer here.

Do not train on the remaining held-out blogs. Do not rerun October 2026 for this decision.
