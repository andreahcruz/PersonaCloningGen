# Checkpoint 250 training mixture

Source: the first 4,000 rows of `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl`, in the same order as the exposure plan. The supervised-token sum is 2,986,457, which matches the segment-006 report. Every row is `split: train`. No new adapter was trained for this count.

| Bucket | Visits | Supervised tokens | Share of tokens |
|---|---:|---:|---:|
| Complete blog articles | 1,600 | 2,047,689 | 68.6% |
| Blog continuations | 600 | 603,320 | 20.2% |
| Blog openings | 800 | 226,859 | 7.6% |
| LinkedIn posts | 300 | 76,477 | 2.6% |
| X posts | 700 | 32,112 | 1.1% |
| Total | 4,000 | 2,986,457 | 100% |

Dear SaaStr titles account for 165 visits, 91 documents, and 74,718 supervised tokens (2.5%). The other blog visits are 2,835 visits, 1,539 documents, and 2,803,150 tokens (93.9%).

## Repeated instructions and families

There are 2,980 distinct instructions. Two of them cover every social visit:

- X, 700 visits: `Write an X post in the style of Jason Lemkin about: a sharp SaaS observation`
- LinkedIn, 300 visits: `Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway`

Those 1,000 visits are 25% of the steps and 3.6% of the supervised tokens. The post text is in the target. The topic is not.

1,096 source documents appear more than once. The maximum is 3. The repeated blog pattern is a complete article plus an opening, a continuation, or both: 508 complete-plus-opening families, 305 complete-plus-continuation, and 274 families with all three. The same article is therefore the target in more than one task.

## Truncation, guests, and labels

Openings and continuations are partial by construction: 1,400 visits.

Of 1,600 complete-article targets, 443 do not end on a sentence mark. 93 of those tails are a link, a "Related" line, or an application note. 350 do not have that boilerplate and still do not end as a sentence. That is the truncated-target count inside the complete-article task. It is an ending check, not a proof that the source file was cut at a token limit.

Ledger authorship on the 4,000 visits is 3,000 ordinary blogs, 644 confirmed target-author social rows, and 356 target-author rows that mention someone else. None of the executed visits is in the withheld uncertain or third-party class. A lead scan still marks 15 documents with guest, interview, or speaker-label language. Admission did not remove those.

Blog instructions are the article titles. Social instructions are the two generic lines above. Topic-label quality for the social half of the mixture is not a label at all.

## What later candidate files add

Of the 1,829 train blogs in `EXP-20261118-001`, 1,604 were already in these visits and 225 were not. That later run already trained the 1,829 and did not beat checkpoint 250.

Of 9,199 admitted train LinkedIn and X documents, 1,000 were visited and 8,199 were not. The visited 1,000 were trained under the two generic prompts. The unvisited posts are additional authentic text, not a new prompt design.

The 43 perspective examples kept by `EXP-20261121-001` include 27 sources that were already in these visits. That file was not cleared for training.
