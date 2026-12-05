# Model selection

Recommendation A. Keep checkpoint 250 for blog generation. The all-blog adapter does not show a reliable advantage on this holdout.

Full-draft style and perspective intervals include zero in both strata and in the pool. The conventional point estimates go the wrong way for the all-blog adapter. The Dear SaaStr point estimates are slightly closer and are not stable: the median full-draft style gap has the opposite sign from the mean.

The all-blog adapter does finish more conventional drafts on a sentence, 27/40 against 17/40, and that paired interval excludes zero. It also repeats the prompted article less often. Those are real, narrow gains. They sit next to missed Dear SaaStr openings, 6 of 40, and no reduction in fabricated citations that clears an interval. Checkpoint 250 already produces the Dear SaaStr frame on all 40 questions.

Do not promote `eff78847eb2caa91bce42ce5fdb10681323ce17f3545410c5a945d521d34ef8c`. Do not spend the remaining 353 eligible articles on another fine-tune. The Dear SaaStr stratum does not show a capability gap that more of those posts would be aimed at. A later training run would need a different reason than this comparison.

Checkpoint 250 remains `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Neither file was modified.
