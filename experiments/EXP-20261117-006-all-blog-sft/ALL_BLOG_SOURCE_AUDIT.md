# All-blog source audit

Cleaned blogs: 3,466. Ledger blogs: 3,466. Every cleaned row matched a ledger id.

Eligible and trained as a complete article: 2721.
Excluded: 745. Every excluded id is in `raw/excluded_blogs.jsonl`.

Historical split of the eligible blogs, left unchanged in the split files:

- train: 1637
- validation: 545
- test: 539

The earlier admitted-blog total was 2,728. Seven of those are session roundups and are excluded here, leaving 2,721.

Exclusion reasons, a blog can have more than one:

- prompt_target_overlap: 448
- excluded_family_sibling: 88
- previous_family_quarantine: 48
- uncertain_authorship_withheld: 48
- gold_family: 35
- collaborative_or_mixed: 26
- cross_split_or_unknown_duplicate: 21
- unresolved_ownership: 19
- confirmed_third_party: 9
- session_roundup: 8
- ellipsis_completeness_review: 6

Session roundups are excluded even though several were historically admitted. They are not author essays.
Prompt-target overlap means the title already appears in the article, so a title prompt would sit inside the supervised text. Those articles were already outside the checkpoint-250 pool.
Uncertain authorship stays withheld. Collaborative and third-party bylines stay out. Gold-family, quarantined, unresolved, and cross-split duplicate records stay out.

Longest frozen sequence: 13494 tokens, source blog:2628. The contract refuses a sequence above 16,384. None of the eligible complete articles failed that check, so no article target was truncated.

Eligible blogs whose complete article was not in checkpoint 250's executed visits: 1124.
Eligible blogs that never appeared in any checkpoint-250 blog visit: 1085.

Validation and test blogs in this file are training text for this adapter. They are not holdouts.
