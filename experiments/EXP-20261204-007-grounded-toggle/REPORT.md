# Grounded toggle selection

No new posts were generated. Joint735 was not loaded. No training, architecture search, or model judge was run. The protected URL reserve and the October gold file were not scored.

The provisional candidates were Joint735 plus Dense RAG and one style exemplar for blogs, and Joint735 plus Dense RAG for LinkedIn and X. Those candidates are not the selected generation recipes. Factual-grounding superiority was not established for any of them.

## Recommendation

| Medium | Grounded OFF | Grounded ON | Evidence supporting selection | Grounding improvement established? | Quality tradeoffs | Confidence |
|---|---|---|---|---|---|---|
| Blog | Joint735, corrected medium contract, no added context | Same writer. Display the existing train-only dense note as a source. Do not put it in the prompt. | On the matched independent subset, dense lowered semantic joint from 5/10 to 2/10 and moved style from 0.687 to 0.835. On the corrected-contract 90, dense plus one style exemplar scored 12/30 against historical context-free 19/30. The opening-prompt panel finished more blogs (15/15 versus 11/15) and did not reduce unsupported numbers (12 versus 11). | No | The development panel closed more blogs. The realistic panels did not, and invented quantities stayed common. | High that prompt injection is not a grounding win |
| LinkedIn | Joint735, corrected medium contract, no added context | Same writer. Display the dense note as a source. Do not put it in the prompt. | On the same nine realistic prompts, dense lowered semantic joint from 6/9 to 4/9. Zero of nine dense posts used a quantity that was in the note and not in the request. Seven of those nine notes were the same passage. The opening-prompt dense cell was 3/10 versus 4/10, with style 0.831 versus 0.726. | No | Dense finished 5/9 versus 7/9 and moved perspective from 0.593 to 0.795. | High |
| X | Joint735, corrected medium contract, no added context | Same writer. Display the dense note as a source. Do not put it in the prompt. | On the same nine realistic prompts, semantic joint stayed 7/9. Zero of nine dense posts used an evidence-only quantity. Style moved from 0.678 to 0.758. The posts stayed short opinions. | No | The 280-character limit still passed 9/9. Retrieval did not add the hiring or fundraising specifics in the stored notes. | High |

Grounded OFF and Grounded ON use the same generation recipe. The toggle, if shipped, changes whether a retrieved Lemkin passage is shown beside the draft. It does not change the draft. Calling that display "more grounded" would overstate the evidence.

## Answers

1. The experiments do not contain sufficient evidence that any retrieval recipe improves factual grounding. They do contain enough evidence to reject the provisional prompt-injection candidates.
2. Dense RAG did not improve factual grounding on LinkedIn. The matched realistic posts did not take quantities from the note, and joint success fell.
3. Dense RAG did not improve factual grounding on X. The matched posts also did not take quantities from the note. Joint success was unchanged.
4. Style exemplars do not have a measured Joint735 gain on the realistic panel. They were not run there as their own arm. On the opening-prompt panel, a style-only LinkedIn draft failed completion. Bundled with dense on blogs, style did not establish grounding and lost on the realistic 90.
5. LightRAG is not preferable for any medium. Joint735 has no saved LightRAG blogs on the realistic panel, because the catalog returned none. On the nine LinkedIn prompts, LightRAG joint success was 2/9, below dense and below no context. The 3B factorial's blog LightRAG gain did not become a Joint735 result.
6. The measured architecture for every medium is Joint735 with no supplemental context, under the corrected single-BOS contract.
7. That writer can ship without further generation. LinkedIn and X were already generated that way on the 90 under the corrected contract. Blog context-free text on that contract was not regenerated; the decision not to inject retrieval uses the historical matched subset and the corrected-contract dense-plus-style arm.
8. The UI, README, and report must say that a shown source is a neighboring training post, not proof that the draft used it; that repeated social labels often retrieve the same passage; that opinion posts are not grounded posts; that LinkedIn has 8 wordings and X has 7; and that the opening-prompt and 3B results are different panels.

## What exists

Realistic topic requests, historical single-BOS contract, no medium line. Generator is Joint735 except where a routed blog cell would have been Pass 2. Semantic joint is `semantic_joint.v1`. Style and perspective use `voice_distance` on the 2026-12-01 profiles `train_blog_excluding_panel`, `train_linkedin`, and `train_x`. Lower distance is closer. Perspective on the subset was recomputed in this reading; style matched the stored value exactly.

| Architecture | Medium | N | Saved | Missing |
|---|---|---:|---:|---|
| No context (arm C) | Blog, LinkedIn, X | 30 each | 90 | 0 |
| Dense only (arm E) | Blog, LinkedIn, X | 10, 10, 10 | 10, 9, 9 | `linkedin-2987805`, `x-2987708` |
| LightRAG only (arm J) | LinkedIn, X | 10, 10 | 9, 8 | all 10 blogs, plus `linkedin-2987805`, `x-2987706`, `x-2987708` |
| Guidance, style, dense, and LightRAG (arm L) | LinkedIn, X | 10, 10 | 9, 8 | all 10 blogs and the same social misses |
| Style only | all | 0 | 0 | not run |
| Dense plus style only | all | 0 | 0 | not run on this panel |
| LightRAG plus style only | all | 0 | 0 | not run |

Opening-sentence social prompts and blog titles, double-BOS contract, lexical joint, first-300 profile. Cells C00–C14 exist. The fresh 15-prompt finalist retained C00, blog C06, blog C08, LinkedIn C01, and X C03. Dense-only and LightRAG-only were screened and then dropped. This panel is not pooled with the realistic 90.

Corrected single-BOS contract on the realistic 90. Blogs are dense plus one style exemplar. LinkedIn and X are the medium line only, so they do not test retrieval. Compared with historical arm C, the contract also differs, so the blog gap is not a pure retrieval effect.

Llama 3.2 3B, 32-step adapters, five prompts. Supplemental only. `EXP-20261204-003` continues that search. It is not a Joint735 result.

## Matched realistic subset

Same prompts. Historical contract. Arm C is no context. Arm E is the shared dense note. N/A means the metric was not a claim count.

| Architecture | N | Style | Perspective | Completion | Length compliance | Semantic joint | Evidence utilization | Supported claims | Unsupported claims | Contradictions | Latency |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|
| Blog, no context | 10 | 0.687 | 0.582 | 6/10 | 10/10 | 5/10 | overlap 15.9 words | 1/10 used an evidence-only quantity | 9/10 posts had an outside quantity | not sentence-coded | 56.4 s |
| Blog, dense | 10 | 0.835 | 0.684 | 7/10 | 10/10 | 2/10 | overlap 10.9 words | 1/10 | 7/10 | not sentence-coded | 50.7 s |
| LinkedIn, no context | 9 | 0.704 | 0.593 | 7/9 | 9/9 | 6/9 | overlap 4.67 | 0/9 | 3/9 | drafts do not use the note | 14.0 s |
| LinkedIn, dense | 9 | 0.720 | 0.795 | 5/9 | 9/9 | 4/9 | overlap 1.89 | 0/9 | 3/9 | drafts do not use the note | 10.8 s |
| X, no context | 9 | 0.678 | 0.937 | 8/9 | 9/9 | 7/9 | overlap 1.11 | 0/9 | 1/9 | drafts do not use the note | 2.0 s |
| X, dense | 9 | 0.758 | 1.006 | 9/9 | 9/9 | 7/9 | overlap 0.56 | 0/9 | 0/9 | drafts do not use the note | 1.4 s |

Panel: `independent-20261203` architecture subset. Contract: historical single BOS, no medium line, no 256/768/2560 ceilings. Profile: 2026-12-01 `train_*`. Metric versions: `completion-assessment.v2`, `semantic_joint.v1`, `voice_distance`. Matched: yes. Eight-word copies of the dense note: 0. Retrieval latency was not stored on these rows.

Evidence-word overlap is not utilization. Overlap fell when the note was added. The supported-claim column is only the deterministic quantity check: a number in the draft and in the stored note, but not in the user request. It is not a sentence-level support rate. LinkedIn and X posts are mostly opinions. They are not evidence of better grounding.

The reading of the saved pairs: LinkedIn dense drafts do not state the retrieved lead. Seven of the nine LinkedIn notes, and three of the nine X notes, are the same AI-implementation passage (`train_5992`). The X hiring and fundraising notes contain specific advice, and the short posts do not carry it. Blog notes are ten different passages. One dense blog and one no-context blog each used an evidence-only quantity, so that count is not a retrieval effect.

Full-panel context-free Joint735, same semantic metric, N=30: blog joint 19/30, LinkedIn 17/30, X 23/30. Those rates are not the subset rates above.

## Corrected-contract 90

`EXP-20261204-006`. This is not a matched retrieval comparison for LinkedIn or X, because those arms received no retrieved note. The blog arm is dense plus one style exemplar. Historical arm C is the context-free comparison and uses the older contract.

| Architecture | N | Style | Perspective | Completion | Length compliance | Semantic joint | Evidence utilization | Supported claims | Unsupported claims | Contradictions | Latency |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|
| Blog, historical no context | 30 | 0.682 | 0.593 | 22/30 | 30/30 | 19/30 | N/A | not scored as zero | not scored as zero | N/A | 51.5 s |
| Blog, dense plus one style | 30 | 0.735 | 0.671 | 18/30 | 30/30 | 12/30 | overlap 20.0; 18/30 notes off the requested story | 3/30 main claims matched the note lead | 26/30 posts had a quantity outside the request and the note | 3/30 conflict with the note lead | 51.4 s generation, 0.14 s retrieval |
| LinkedIn, historical no context | 30 | 0.754 | 0.754 | 20/30 | 29/30 | 17/30 | N/A | N/A | N/A | N/A | 14.1 s |
| LinkedIn, corrected contract, no retrieval | 30 | 0.793 | 0.740 | 16/30 | 29/30 | 13/30 | no note was supplied | N/A | N/A | N/A | 12.8 s |
| X, historical no context | 30 | 0.702 | 0.896 | 26/30 | 30/30 | 23/30 | N/A | N/A | N/A | N/A | 1.8 s |
| X, corrected contract, no retrieval | 30 | 0.707 | 0.829 | 29/30 | 30/30 | 26/30 | no note was supplied | N/A | N/A | N/A | 1.8 s |

Profile column is the 2026-12-01 profile. First-300 distances were also scored in `EXP-20261204-006` and are not mixed into this column. The blog rows are the same prompts and different contracts. Do not read 12/30 versus 19/30 as a pure dense effect. It is still the only full-panel measurement of the provisional blog candidate, and that candidate did not win.

Northwind, 18 planted facts, corrected contract, kept separate. The fact is in the user instruction. Blog still received a Lemkin dense note, which does not contain Northwind. Supplied figure present: blog 5/6, LinkedIn 3/6, X 3/6. Extra quantities remained common. This is instruction following, not retrieval grounding. The earlier double-BOS Northwind reading found the same pattern: C06 matched C00 on the planted figures and did not stop invention. Sixteen of 18 dense lookups were unsupported for the fictional company.

## Opening-prompt panel, kept separate

`EXP-20261204-004`. Lexical joint, first-300 distances, double BOS. Not semantic joint. Not the realistic requests.

| Cell | What it adds | Panel | N | Finished | Lexical joint | Style | Perspective | Posts with an unsupported number | Seconds |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Blog C00 | medium line only | fresh 15 | 15 | 11 | 11 | 1.283 | 1.264 | 11 | 31.4 |
| Blog C06 | dense plus one style exemplar | fresh 15 | 15 | 15 | 14 | 1.395 | 1.018 | 12 | 35.8 |
| Blog C05 | LightRAG | round 2 | 10 | 7 | 7 | 1.482 | 1.199 | 5 | 23.3 |
| Blog C00 | medium line only | round 2 | 10 | 4 | 4 | 1.450 | 1.616 | 7 | 24.3 |
| LinkedIn C00 | medium line only | round 2 | 10 | 6 | 4 | 0.726 | 0.577 | 8 | 17.4 |
| LinkedIn C04 | dense | round 2 | 10 | 7 | 3 | 0.831 | 0.754 | 5 | 15.0 |
| X C00 | medium line only | round 2 | 10 | 9 | 2 | 0.979 | 0.988 | 1 | 2.1 |
| X C05 | LightRAG | round 2 | 10 | 9 | 4 | 1.128 | 1.039 | 2 | 1.5 |

Blog C06 is the only Joint735 cell that clearly finished more posts. It did so on the opening-prompt panel, moved style farther, and did not reduce unsupported numbers. LightRAG's round-2 blog gain was not retested on the fresh 15. LinkedIn dense lost joint success and style. The higher X LightRAG lexical joint is the weak word-overlap gate; the experiment report says LightRAG produced more headline-only posts.

## Supplemental 3B factorial

`EXP-20261204-002`, round 1, five prompts, lexical joint. Not Joint735.

| Medium | Contrast | Joint-success change | Other measured change |
|---|---|---:|---|
| Blog | LightRAG versus none | +0.63 of 5 | style unchanged |
| Blog | Dense versus none | +0.19 | style closer by 0.32; 0.50 more copy failures |
| Blog | Style examples | -0.29 | style closer by 0.11 |
| LinkedIn | Dense versus none | -0.69 | 0.94 more copy failures |
| LinkedIn | LightRAG versus none | -0.75 | retrieval hurt |
| LinkedIn | Style examples | +0.33 | style almost unchanged |
| X | Dense versus none | -0.56 | more posts over 280 characters |
| X | LightRAG versus none | -1.0 | platform passes -1.19 |

`EXP-20261204-003` found that a context-free 3B model can follow a planted fact without retrieval training, and that evidence-word overlap is not grounding. Those rankings were not reused to select the toggle.

## Selection rule

The simplest measured recipe with the best balance is Joint735 with no added context, on every medium. A small style loss would have been acceptable if grounding had improved. It did not. Dense did not raise evidence utilization, did not raise supported quantities, and lowered or tied semantic joint on the matched realistic prompts. LightRAG and style exemplars were not better on the Joint735 evidence that exists.

No new combination was introduced to fill the missing cells. The missing cells are style-only, dense-plus-style, and LightRAG on the realistic Joint735 panel, plus corrected-contract dense for LinkedIn and X. They are not required to reject the provisional candidates.
