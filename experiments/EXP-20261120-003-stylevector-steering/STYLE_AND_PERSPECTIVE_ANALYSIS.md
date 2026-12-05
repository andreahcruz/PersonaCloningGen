# Style and perspective

The primary comparison is checkpoint 250 with steering against checkpoint 250 without it. Steering did not add authorial style on top of the adapter. The only style interval that excludes zero is L15 α 1.0, and it excludes zero in the worse direction (+0.194).

Two strong settings moved October perspective closer: L15 α 1.0 by 0.224, with the interval excluding zero, and L23 α 1.0 by 0.168, with the interval including zero. Those are the same settings that lengthened the drafts and increased first-person tokens. L15 α 1.0 added about 31 first-person tokens and 6.5 question marks per draft, raised the citation-artifact rate from 0 to 0.50, and added about 380 words. Four of those twelve drafts hit the 2,008-token cap. Adjacent-sentence word overlap rose by 0.018 [+0.004, +0.031]. The existing repetition rate stayed 0, so the extra questions and first person are not the same thing as repeated 8-grams.

An unsteered checkpoint draft on the Carta solo-founder title opens from the statistic and the author’s prior belief. The L15 α 1.0 draft on the same seed opens with a longer first-person career claim and a tangled sentence about how common solo founders are. That is the over-stylization the counts are measuring. It is not a cleaner statement of the author’s perspective.

On the base model, L23 α 1.0 did move October style closer at full length and at 200 and 400 words. Perspective did not follow. One opening, the CFO title, changes from a readable “when to hire a CFO” lead into “When to Hire That $$ (You Need) CEO,” which is on-topic only loosely and is less coherent than the unsteered draft. The style-distance gain on the base model is therefore not evidence that steering recovered the author’s perspective, and the resulting style mean, 1.404, remains far from checkpoint 250’s 0.626.

Topic coverage did not show a clean drift on the adapter except as wide intervals. The base L15 α 1.0 topic drop, −0.138 [−0.260, −0.026], does exclude zero. Dear SaaStr openings were not produced by the steered drafts at a rate that excludes zero.
