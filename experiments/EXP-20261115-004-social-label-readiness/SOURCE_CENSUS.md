# Reconciled source census

Checkpoint 250 stays the retained adapter, SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No training run was started. Counts come from `config/reconcile_census.py` and `metrics/census.json`. Admitted rows are the EXP-20261111-007 ledger. A visit is one use of a document in an execution file.

## Admitted train is 10,841 documents

| Format | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Blog | 1,642 | 546 | 540 |
| LinkedIn | 458 | 85 | 83 |
| X | 8,741 | 1,173 | 1,166 |
| Total | 10,841 | 1,804 | 1,789 |

Those format counts sum to 10,841. Every one of those train rows has `split: train` and a `group_id`. Validation, test, gold-family, and unresolved rows are not in this train set.

## Why the one-pass proposal said 10,832 visits

10,841 divided by the gradient-accumulation size of 16 leaves a remainder of 9. The earlier one-pass option dropped the 9 shortest admitted-train X posts so the visit count would be divisible by 16. That drop is a batching rule, not an ownership rule. Those 9 posts remain train-owned. Each has 12 words and 13 supervised tokens.

| Document | Supervised tokens | Group |
| --- | ---: | --- |
| `x:11757` | 13 | `e642d35dc6a54230e21d28563f561877f7c89a0a9134d60b8f8d4570fa6a29b9` |
| `x:11785` | 13 | `2a21e6ebc643f1b44c919191d3a811e7e478316cf70ae9838557bb8c35538a7d` |
| `x:12504` | 13 | `7f626f09770a1afd403d718c21333a93de44089e04d2061ea93e1534a66edfb1` |
| `x:1390` | 13 | `6b14d9cac79bcbbdfe4b265f0c054789ac4140a9eaa4f2d8ef32d4496b0bd68e` |
| `x:14086` | 13 | `634963e119caf79741a90ea8d4b1de0ba37a80048ac37e15243fda388bb51d67` |
| `x:14457` | 13 | `1653d1403fc0b9bd309f18e26dea311c02ece90afb373d953efca4eb0bf27e1e` |
| `x:15602` | 13 | `842b66b2104120de50fc6031943b654ebd623f090522f103eacc10def6bb8cba` |
| `x:17166` | 13 | `72ef211aa06041de4e17ccfe1fb03ea26d9816ce655433a3caddf98f74a8131b` |
| `x:17813` | 13 | `5e73a9c397aaed3470098273b0da62b1830d33fcec1226fee13beee1efac10df` |

10,841 minus these 9 is 10,832 visits and 677 optimizer steps. This preparation does not adopt that drop.

## Blogs Design A did not use

Twelve admitted train blogs are absent from Design A. Two are session roundups and stay out of the ordinary-article pool:

| Document | Words | Supervised tokens | Decision |
| --- | ---: | ---: | --- |
| `blog:2126` | 525 | 770 | Hold out. "Top 10 Sessions for SaaStr Annual 2023." |
| `blog:2998` | 338 | 527 | Hold out. "The Top 10 Most Popular Sessions for 2021 SaaStr Annual." |

The other ten are ordinary admitted articles, 13,498 supervised tokens: `blog:51`, `blog:126`, `blog:447`, `blog:709`, `blog:945`, `blog:1716`, `blog:1924`, `blog:2199`, `blog:2740`, `blog:2875`. The full ordinary train blog pool is the 1,642 admitted train blogs minus those two roundups: 1,640 articles and 2,095,071 supervised tokens.

## Unused admitted social documents

Design A did not visit 158 admitted train LinkedIn posts (37,246 supervised tokens) or 8,047 admitted train X posts (368,630 supervised tokens). All of them have an established train split. They are not new documents, and they are not validation or test rows.
