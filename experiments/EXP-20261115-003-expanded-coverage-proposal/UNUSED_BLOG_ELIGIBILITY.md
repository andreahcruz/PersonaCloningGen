# Unused blog eligibility

A blog is unused here when its cleaned id is in neither the checkpoint-250 training visits nor the Design A training visits. There are 1,836 such blogs of at least 50 words. The id, title, word count, split, and admission reason are in `raw/unused_blogs.jsonl`.

## Split of the 1,836

| Disposition | Blogs |
| --- | ---: |
| Already admitted | 1,098 |
| Excluded or held | 690 |
| Authorship review | 48 |

The 1,098 admitted blogs are 12 train, 546 validation, and 540 test. The validation and test articles are complete and authentic. They are also the held-out families. They are not candidates.

## The only new train-owned articles

These 12 already passed admission and already sit in train families. They were simply never visited.

| Id | Words | Supervised tokens | Title |
| --- | ---: | ---: | --- |
| blog:51 | 1,067 | 1,430 | Dear SaaStr: Should I Take On Venture Debt? |
| blog:126 | 1,623 | 2,486 | Palantir: The Greatest Enterprise Software Company Of All Time Ever? Could Be. |
| blog:447 | 911 | 1,222 | The Simple Guide to When to Vibe Code an App. And When Not To. |
| blog:709 | 1,032 | 1,458 | How Anthropic Rocketed to $4B ARR — And Why Your B2B Playbook May Already Be Obsolete |
| blog:945 | 863 | 1,272 | 5 Interesting Learnings from ServiceTitan at $840,000,000 in ARR |
| blog:1716 | 312 | 394 | Dear SaaStr: What Was it Like Acquiring Your First Customer? |
| blog:1924 | 650 | 976 | 5 Interesting Learnings From Bill at $1.2 Billion in ARR |
| blog:2126 | 525 | 770 | Top 10 Sessions for SaaStr Annual 2023 — So Far |
| blog:2199 | 922 | 1,231 | What’s the “Right” CAC These Days? The One You Can Afford |
| blog:2740 | 2,009 | 2,688 | A Basic Structure for a VP, Sales Comp Plan: 50/50/25+ (Updated) |
| blog:2875 | 250 | 341 | Reinvent the Wheel on Product. Not on Pricing. |
| blog:2998 | 338 | 527 | The Top 10 Most Popular Sessions for 2021 SaaStr Annual — So Far! |

`blog:2126` and `blog:2998` are session roundups. They are already admitted, and they are the wrong addition if the goal is ordinary author essays. Hold both out of the next file. The other 10 are ordinary admitted train articles, 13,498 supervised tokens, and should be preferred over repeating an article Design A already used.

## Why the other unused blogs stay out

Authorship rules on the 1,836, from the existing attribution function:

| Rule | Blogs |
| --- | ---: |
| Ordinary user-attested blog | 1,748 |
| Unattributed recap or interview | 52 |
| Explicit collaboration | 21 |
| Explicit other byline | 9 |
| Contextual speaker turns | 5 |
| Guest marker in the title or opening | 1 |

The ordinary majority is mostly the validation and test split, not a hidden train pool. Exclusion reasons on length-eligible blogs include prompt-target overlap (448), excluded family siblings (88), previous family quarantine (48), gold family (35), collaborative or mixed (26), cross-split duplicates (21), unresolved ownership (19), third party (9), and an ellipsis ending (6). No complete original was rebuilt from an opening or a continuation. The 30 blogs that were auxiliary-only in checkpoint 250 are already complete-article rows in Design A.
