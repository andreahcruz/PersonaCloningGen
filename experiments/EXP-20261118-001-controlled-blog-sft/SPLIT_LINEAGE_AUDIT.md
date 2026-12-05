# Split lineage

The 3,466 cleaned blogs in `data/cleaned/jasonlemkin_blog.jsonl` are governed by the source-family assignments in `experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl`, SHA-256 `1e3ae21d2dd857c097b8d6816bb0941376d3f6719d142bd0f78a8c1848a8b3f6`. The document ledger in `experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl` is the row-level application of that assignment. No source family is assigned to more than one of train, validation, and test.

`experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl` is a later opening/continuation relabel file. It covers 3,383 blog source lines and is not the assignment for these 3,466 documents. No 212-document workbook split assigns these 3,466 blogs. That earlier workbook and this family split are different objects.

| Partition | Documents | Source families |
| --- | ---: | ---: |
| Train | 2,094 | 1,947 |
| Validation | 677 | 675 |
| Test | 676 | 674 |
| Unresolved | 19 | none; `group_id` is null |
| Total | 3,466 | 3,296 assigned families |

Admitted by the November ledger, before this experiment's title-overlap correction: train 1,642, validation 546, test 540.

The recovered-blog file `experiments/EXP-20261117-007-prompt-overlap-audit/RECOVERABLE_BLOGS.jsonl` contains 434 rows. Counted by source ID, the historical splits are train 215, validation 108, and test 111. Those three counts sum to 434. The sentence in that experiment's markdown that says 112 test documents is a writing error. No missing source ID was inferred.

Checkpoint 250's executed blog visits come from the train side of this same split. None of the frozen validation or test prompt IDs appear in `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl`. The EXP-20261117-006 all-blog adapter trained on historical validation and test blogs and is not a clean baseline here.

The raw file `data/jasonlemkin_blog.jsonl` has 3,502 records. Thirty-six of those URLs are absent from the cleaned file. Thirty match the existing event-promotion scrubber. The other six are event listings the scrubber missed (`SaaStr Annual` speaker, ticket, and party headlines at raw lines 2078, 2961, 2989, 3017, 3110, and 3112). All 36 stay out. No separate audit identifies any of them as an eligible essay.
