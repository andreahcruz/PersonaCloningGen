# Model selection

Keep checkpoint 250. Its hash is unchanged: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

Do not promote the seed-43 adapter `2ebfacc4cf1d9e679882db28b47b9f7223761b38f05bf3e70f16308d95f2a7fd`. It did not beat checkpoint 250 on the pooled style or perspective comparisons. The X gap favors the original checkpoint and is not a reason to replace it. The longer LinkedIn drafts are not a promotion result.

The original 4,000-visit, 250-step recipe is stable enough to remain the baseline. A second seed reproduced the loss path and the pooled voice scores. That is not a claim that another mixture or a longer schedule could not do better. Those questions were already tested in the blog-only runs and are not reopened here.
