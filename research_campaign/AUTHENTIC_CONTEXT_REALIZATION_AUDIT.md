# Authentic context realization

These rows are supervised content realization, not retrieved evidence. The builder reads up to three dollar amounts or percentages from a train-owned post, puts them in the user instruction, and uses the original post as the target. A system line says the figures were read from the training post. Every required string is checked to occur in the target. The reserved development and confirmation groups are excluded. Posts that do not fit in 4,096 tokens are dropped rather than cut.

| Slice | Rows |
|---|---:|
| Realization rows | 1,728 |
| Rows whose required list contains a dollar amount | 1,387 |
| Percent-only rows, excluded from training | 341 |
| Dollar rows with 3 required figures | 1,164 |
| Dollar rows with 2 | 105 |
| Dollar rows with 1 | 118 |
| Complete articles | 1,426 |
| Short posts | 302 |

The first realization row in the file requires only "100%". That is a weak fact, and the training loader skips every realization row with no dollar amount. Five dollar rows have only a trivial amount such as a one-character figure. They are few enough to leave in and not treat as the curriculum.

The target is the authentic post, so a model can satisfy the loss by writing the post from the title and treating the figure list as optional. The loss does not force the figure tokens to be more important than the rest of the article. This is a real limit of target-derived realization. The short counterfactual rows are the control that changes one number and changes the target.

No required paragraph is pasted into the prompt. The prompt adds the extracted figure strings to the historical instruction. Some of those strings are short enough to be easy to copy, and some are large reported amounts. Provenance is `context_origin: target_derived` on every realization row.
