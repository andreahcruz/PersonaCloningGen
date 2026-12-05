# Reassessment of the saved 150 pairs

The file `EXP-20261117-002-contrastive-style/CONTRASTIVE_PAIR_CANDIDATES.jsonl` was read and not modified. Revised labels are in `metrics/reassessed.json`.

| | Old checker | Corrected checker |
| --- | ---: | ---: |
| Suitable / content-ok | 15 | 17 |
| Questionable / warning | 104 | 77 |
| Unsuitable / hard fail | 31 | 56 |

The corrected checker is stricter about figures and copies, and looser about capitalized words. A warning is not a pass. `CONTENT_OK` means no hard failure and no warning, including an added “However.”

By format the corrected counts are:

| Format | Content-ok | Warning | Hard fail |
| --- | ---: | ---: | ---: |
| Blog | 2 | 26 | 22 |
| LinkedIn | 0 | 25 | 25 |
| X | 15 | 26 | 9 |

Movement from the old label:

| Old | New | Pairs |
| --- | --- | ---: |
| Suitable | Content-ok | 5 |
| Suitable | Warning | 10 |
| Questionable | Content-ok | 12 |
| Questionable | Warning | 62 |
| Questionable | Hard fail | 30 |
| Unsuitable | Hard fail | 26 |
| Unsuitable | Warning | 5 |

Ten of the old suitable pairs are warnings because they add “However” or “It is,” spell a small number differently, or keep only part of a two-word name. `blog-007` and `linkedin-002` are the connective cases. Their claims were not the thing that changed.

Of the 43 pairs whose only old failure was the capitalized-token rule, 11 are content-ok, 24 are warnings, and 8 are hard failures. The 8 are `blog-027` (`100x` dropped), `linkedin-004` (a multiplier), `linkedin-016` and `linkedin-029` (a percent), `linkedin-027` and `linkedin-049` (a year), and `linkedin-008` and `x-030` (a two-word name). Those 43 are not accepted as a block.

Pairs that stay out for a reason the reading already supported:

- `blog-015` is a hard fail because `$4` was added beside `$4m` and `$400,000`.
- `blog-031` is a hard fail because `$400m` and `20%` were dropped.
- `blog-005`, `blog-009`, and `blog-016` are hard fails for a shared run of 18 or more words.
- `blog-013` (`$200k` written as `$200,000`) is a warning, not a hard fail. The amounts match. The warning is “However” plus a small-number difference.
- `x-017` (`30` written as “thirty”) is a warning because the source already ended on an ellipsis. The numbers match.

A case the corrected checker accepts and should not be treated as clean: `blog-022` is content-ok, and the rewrite drops the clause “which Chris argues.” A single given name is not a checked name. That is a false negative of this checker, and it is why content-ok is not a human clearance.
