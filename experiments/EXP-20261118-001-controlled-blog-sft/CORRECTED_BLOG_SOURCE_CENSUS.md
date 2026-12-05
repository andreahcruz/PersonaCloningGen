# Corrected blog source census

Training uses authentic train-owned blogs only. The title repeating inside the article is not an exclusion. Original heading lines stay in the target.

Included training documents: 1,829, in 1,775 source families.

- 1,614 were already admitted train blogs after the eight session-roundup titles were removed from the admitted pool. Five of those roundups were train documents.
- 215 are the train rows of the corrected title-overlap recovery. Their bodies are unchanged.
- 23 additional train candidates were removed because an exact word-trigram cosine with another train candidate was at least 0.80. The shorter document was dropped. The pairs are in `raw/excluded_train_candidates.jsonl`.
- Zero train candidates were a near-duplicate of a validation or test blog at that threshold.

Validation and test blogs, including the 108 and 111 recovered title-overlap documents, are not in the visit file. Third-party, mixed-authorship, quarantined, unresolved, incomplete, gold-family, and session-roundup records stay out. The machine-readable included list is `raw/included_train.jsonl`.

Complete-article supervised tokens are 2,083,640 from conventional essays and 159,319 from Dear SaaStr posts. Auxiliary visits follow the same per-document rate for both formats: 786 conventional and 129 Dear SaaStr openings, 600 conventional and 86 Dear SaaStr continuations. Dear SaaStr was not given extra visits.

Every eligible training blog appears once as a complete article. Openings are 915. Continuations are 686.
