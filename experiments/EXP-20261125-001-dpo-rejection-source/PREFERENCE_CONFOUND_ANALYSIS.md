# Preference confound analysis

The 12 training articles are the same in both preference files. Chosen length ranges from 325 to 3,975 words, with a median of 556. Base rejections range from 381 to 636 words, median 542, word ratio 0.138 to 1.400. Checkpoint-250 rejections range from 365 to 632 words, median 581, word ratio 0.146 to 1.887. The low ratios come from the 3,975-word article. Most other pairs are closer in length. Training still truncates every sequence to 896 tokens, so the longest authentic article is not seen in full.

On the development screen, DPO minus checkpoint 250 is −0.067 on full style and −0.025 on first-200 style. The first-200 interval includes zero. Fixed-length style therefore does not show the same separation as the full draft. Perspective is −0.142, and that interval is below zero. Mean length differs by +75 words, and that interval includes zero.

The format split qualifies that average. Dear SaaStr drafts are not longer, and their full-style interval is below zero. Conventional drafts are longer by about 409 words, and their full-style interval includes zero while perspective is closer. Length is a plausible contributor on the conventional half. It does not account for the Dear SaaStr full-style movement by itself.

Source 8-gram overlap is lower for DPO than for checkpoint 250, mean difference −0.125, interval [−0.375, 0]. That is not evidence of increased copying. Repetition stays near zero. Citation artifacts are 0.08 for DPO and 0.13 for checkpoint 250.

These comparisons do not identify a single cause. They are consistent with a style and perspective shift that is uneven across formats and partly tangled with length on conventional titles. A length-controlled preference experiment was not run.
