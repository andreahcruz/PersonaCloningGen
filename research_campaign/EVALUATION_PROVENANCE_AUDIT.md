# Evaluation provenance audit

Checked on 2026-11-26 from manifests, the document ledger, checkpoint 250's execution rows, and the frozen topic files. No confirmation, validation, or test title was generated. Article bodies were not printed.

The family split is `experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl`, SHA-256 `1e3ae21d2dd857c097b8d6816bb0941376d3f6719d142bd0f78a8c1848a8b3f6`. The ledger applies it: 1,947 train families, 675 validation families, 674 test families. No family is in more than one of those three partitions. The October style profile is built from the earliest unchanged train posts, 40 per medium. It is not built from the validation or test partitions.

## Known contaminated families

The 24 development topics are all validation families. They were the model-selection panel for reverse-instruction SFT, DPO, Critique-Post-Edit, retrieval, and the later literature screens. Their generations and reference overlaps have been read repeatedly. They cannot support a fresh independent claim.

The 32 consumed final-test topics are all test families. `experiments/EXP-20261121-008` used them. They stay excluded from development and from any new claim of independent validation.

Sixteen validation group ids appear in checkpoint 250's execution rows, covering 16 rows. Nine of those ids are cleaned-blog families. None of the 16 is one of the 24 development families or one of the 24 confirmation families. Those 16 families were touched by training and are not eligible.

`EXP-20261117-006` trained an all-blog adapter on historical validation and test blogs. That adapter is not a clean baseline. Its training file is a different assignment from the current family split, so this audit does not treat every current test family as trained, and it also does not treat them as untouched.

## Reserved confirmation topics

The 24 confirmation topics are validation families. They do not overlap the development families or the 32-topic test. None of their families is in the 16 training-visit families. `experiments/EXP-20261120-002-reverse-instruction-sft/CONFIRMATION_RESULTS.md` says confirmation was not executed, because neither reverse-instruction checkpoint cleared the development rule. They remain reserved for that protocol. This audit does not reassign them and does not open them.

Reservation is enough to keep them out of the new comparison. Even though they were not generated and were not in the checkpoint-250 visit list, they were drawn from the same validation pool that supplied the development panel, and the selection rule that created them has already been used.

## Uncertain families

The remaining validation families, after removing the 24 development families, the 24 confirmation families, and the 16 families in the training visits, are not established as untouched. Absence from `execution_dataset.jsonl` only shows that those rows were not checkpoint-250 visits. It does not show that the bodies were absent from retrieval experiments, paraphrase construction, reward text, prompt audits, or the historical all-blog adapter.

The remaining test families have the same limit. The 32 consumed topics are excluded. The others were not shown to be free of every reference-based audit.

The 19 unresolved cleaned-blog rows have no family id. They are not a panel.

## Potentially eligible material

No existing local family set is eligible for a fresh independent claim.

A document's presence in `data/cleaned/jasonlemkin_blog.jsonl` is not, by itself, contamination. The obstacle is the missing negative evidence: this audit cannot show that the leftover families avoided retrieval, reward construction, and earlier reference scoring.

## Conclusion

An existing local panel cannot be scientifically justified as independent. The confirmation topics stay reserved for the unused reverse-instruction protocol. A new external corpus remains necessary. Sitemap metadata found after the 2026-03-26 scrape is not that corpus until authorship and near-duplicate checks are done on the texts themselves. No candidate was scored in this audit.
