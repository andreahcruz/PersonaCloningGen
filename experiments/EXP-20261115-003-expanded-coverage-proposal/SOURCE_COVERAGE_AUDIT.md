# Source coverage

Checkpoint 250 remains the retained adapter, SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. This audit does not train and does not edit the split file.

Counts come from `config/audit_coverage.py`. Cleaned rows are the source files. Admitted rows are the length-eligible records that passed EXP-20261111-007. A training visit is one use of an admitted document in an execution file. Those three numbers are not interchangeable.

## Cleaned sources

| Format | Cleaned rows | At or above the old length floor | Below the floor |
| --- | ---: | ---: | ---: |
| Blog | 3,466 | 3,466 (floor 50 words) | 0 |
| LinkedIn | 2,006 | 809 (floor 50 words) | 1,197 |
| X | 24,277 | 19,960 (floor 12 words) | 4,317 |

The floors are the historical eligibility cut. They are not a style judgment. Every cleaned blog is at or above 50 words.

## Admitted documents

Admission is the EXP-007 ledger. A cleaned row is not train-eligible just because it exists.

| Format | Train | Validation | Test | Admitted total |
| --- | ---: | ---: | ---: | ---: |
| Blog | 1,642 | 546 | 540 | 2,728 |
| LinkedIn | 458 | 85 | 83 | 626 |
| X | 8,741 | 1,173 | 1,166 | 11,080 |

Validation and test documents stay out of every training proposal in this directory. Gold-family blogs in the ledger: 35. They stay out. Unresolved-ownership blogs: 19. They are not assigned to train.

## What checkpoint 250 and Design A already used

Design A trained on 1,630 blogs, 300 LinkedIn posts, and 694 X posts. The admitted train rows that were not in that file:

| Format | Unused admitted train documents | Supervised tokens |
| --- | ---: | ---: |
| Blog | 12 | 14,795 |
| LinkedIn | 158 | 37,246 |
| X | 8,047 | 368,630 |

No cleaned X row carried a repost or quote marker. The additional train-owned mass is unused admitted posts, not a new scrape.

## What is not available for training

- 546 validation blogs and 540 test blogs.
- 85 validation and 83 test LinkedIn posts.
- 1,173 validation and 1,166 test X posts.
- 690 length-eligible blogs already excluded or held for review, including 26 collaborative, 9 third-party bylines, 35 gold-family, and 19 unresolved.
- 48 blogs held in authorship review, including unattributed recaps.
- 5,514 below-floor social posts. None has an official split. See `SHORT_SOCIAL_STYLE_AUDIT.md`.
