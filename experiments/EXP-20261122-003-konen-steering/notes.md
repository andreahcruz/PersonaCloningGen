# Question

Does Konen Equation 5, at lambda 1.0 on layers 18, 19, and 20, move the base model or checkpoint 250 closer to the October style profile?

# Held fixed

The 12 validation titles, seed 260, the one-line prompt, and the October scorers. Unsteered drafts are copied from EXP-20261121-007. The StyleVector direction was not loaded. The frozen test was not read.

# Result

Lambda 0 matched the unsteered greedy decode on both models. Lambda 1.0 made the drafts non-linguistic. October style and topic coverage moved the wrong way. No arm was promoted.

# Failures

The first checkpoint attempt failed because the PEFT wrapper does not expose `model.model.layers`. The script was corrected and resumed. The 12 base drafts from the first process were kept.
