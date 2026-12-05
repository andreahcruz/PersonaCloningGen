# Social topic coverage

The eligible counts and the topic-row counts measure different things. Adding them as if they were one partition produces a false discrepancy.

## Reconciled counts

Eligible source documents, after frozen groups, the holdout, and the word floors:

| Medium | Eligible sources |
| --- | ---: |
| X | 8,345 |
| LinkedIn | 446 |

Rows in the built curriculum, counted by source:

| Medium | Sources in the curriculum | Persona row | Topic row | Persona only |
| --- | ---: | ---: | ---: | ---: |
| X | 8,356 | 8,356 | 1,318 | 7,038 |
| LinkedIn | 446 | 446 | 200 | 246 |

Every topic row sits on a source that also has a persona row. There are no topic-only sources.

The curriculum has 11 more X sources than the eligible set. Those 11 are joint-sample rows reused after the newer word floor. They are context-free persona supervision, not a new topic campaign.

The arithmetic that closes the reported counts:

- X: 1,318 topic rows + 7,012 unanchored posts + 15 posts whose topic row was removed = 8,345 eligible sources.
- LinkedIn: 200 topic rows + 214 unanchored posts + 32 posts whose topic row was removed = 446 eligible sources.
- 15 + 32 = 47, which is the recorded `removed_ai_topic_rows` from the last curriculum build.

The per-medium split of those 47 is reconstructed from the residuals. The build log stored the total, not the medium split. Persona copies of the removed AI topic rows remain, so those posts are still trained as context-free style examples.

## How a label is accepted

The coverage labeler does not use embeddings. It requires a taxonomy anchor as a whole word or phrase, keeps the longest anchor, and leaves the post unlabeled when a rival anchor is within three characters of that length. Promo phrases are rejected. Bare “pricing” and “gross margin” were removed from the anchor lists after false positives.

Accepted topic rows in the curriculum:

| Topic | X | LinkedIn |
| --- | ---: | ---: |
| AI adoption | 354 | 73 |
| Sales leadership | 264 | 35 |
| Startup hiring | 136 | 16 |
| Startup investors | 88 | 5 |
| Startup boards | 81 | 4 |
| Startup fundraising | 78 | 14 |
| Startup competition | 76 | 10 |
| Customer success | 55 | 9 |
| Customer retention | 49 | 10 |
| Outbound sales | 38 | 8 |
| Customer churn | 29 | 1 |
| SaaS pricing | 22 | 4 |
| Growth efficiency | 19 | 4 |
| Multi-product strategy | 14 | 5 |
| Product-market fit | 11 | 1 |
| Founder-led sales | 4 | 1 |

AI is 354 of 1,318 X topic rows and 73 of 200 LinkedIn topic rows. The word cap kept AI topic words at or under 25% of topic words. The resulting AI topic-token share on the packed curriculum is 0.257.

## What another labeling pass would and would not change

The 7,012 X posts and 214 LinkedIn posts without an anchor are legitimate context-free persona examples. They teach the medium and the author's ordinary voice. They do not teach topic adherence. Labeling them again with the same anchors will mostly reproduce the same rejections.

The thin cells are the reason to label further, and only those cells: founder-led sales (4 X, 1 LinkedIn), product-market fit (11 and 1), customer churn on LinkedIn (1), and SaaS pricing (22 and 4). LinkedIn topic diversity is concentrated in AI adoption and sales leadership. A targeted pass over LinkedIn posts for the missing SaaS topics can add conditioned rows. A new full-corpus campaign is not justified by this audit.

No new labeling run was started.
