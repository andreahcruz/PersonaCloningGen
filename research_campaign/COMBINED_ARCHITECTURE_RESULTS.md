# Combined architecture results

Exploratory comparison on three development titles. The same title, instruction family, and topic seed were used across conditions. Decoding stayed at temperature 0.7, top-p 0.9, and repetition penalty 1.15. Style is the train-owned distance for that medium. Lower is closer to the reference. Raw distances are not compared across mediums. Topic coverage is a lexical proxy. The historical blog distance is in the CSV and moves in the same direction as the train-owned blog distance on this panel.

The row-level record is `research_campaign/MULTIMEDIUM_ARCHITECTURE_ABLATION.csv`. Raw prompts and answers are in `experiments/EXP-20261201-001-medium-aware-architecture/raw/runs.jsonl`.

## Conditions

- A is fine-tuning only, one user turn.
- B adds a short medium task note in the system message.
- C adds the compact empirical format profile, not the YAML heading template.
- D adds a topic slice of the persona profile, or the global summary when the title overlaps fewer than two stored phrases.
- E adds dense train-owned excerpts.
- F adds LightRAG relationship notes from a query copy of the frozen snapshot.
- G adds up to two same-medium style examples, with an instruction not to continue or copy them.
- H is the per-medium set that looked complementary on A–G. Blog H is only B, so those three drafts are the B drafts. X H is C+D. LinkedIn H is E+F.
- I asks for B through G together, drops repeated paragraphs, and drops blocks from the end until the prompt fits the budget.

Blog prompts were limited to 768 tokens and social prompts to 1,536, inside the 4,096-token reliable total. On blog I, factual excerpts and LightRAG were dropped for development:00 and development:04. LightRAG alone was dropped for development:06. Those three drafts are not a complete stack.

## Mean results

Three titles per cell. Style and topic are means.

| Medium | Condition | Style | Topic | What the stops did |
|---|---|---:|---:|---|
| Blog | A | 0.594 | 0.963 | 3 EOS |
| Blog | B / H | 0.546 | 0.926 | 3 EOS. Weak fallback, not a 0.05 style gain. |
| Blog | C | 0.678 | 0.963 | 3 EOS. Style moved away. |
| Blog | D | 0.571 | 0.731 | 3 EOS. Topic fell. |
| Blog | E | 0.626 | 0.889 | 2 EOS, 1 length. One high-confidence incomplete. |
| Blog | F | 0.573 | 0.852 | 3 EOS. One high-confidence incomplete. |
| Blog | G | 0.785 | 0.694 | 3 EOS. Largest style and topic loss. |
| Blog | I | 0.649 | 0.889 | 3 EOS. One 8-word overlap with retained context. |
| X | A | 0.390 | 0.694 | 2 length, 1 EOS |
| X | B | 0.429 | 0.574 | 2 length, 1 EOS |
| X | C | 0.385 | 0.769 | 3 length |
| X | D | 0.405 | 0.815 | 2 length, 1 EOS |
| X | E | 0.428 | 0.509 | 3 length |
| X | F | 0.421 | 0.667 | 2 length, 1 EOS |
| X | G | 0.445 | 0.620 | 3 length |
| X | H | 0.588 | 0.593 | 2 EOS, 1 length. The pair did not keep the individual gains. |
| X | I | 0.383 | 0.852 | 3 length. One dangling function word. |
| LinkedIn | A | 0.403 | 0.648 | 1 EOS, 2 length |
| LinkedIn | B | 0.715 | 0.704 | 3 EOS. Style moved far away. |
| LinkedIn | C | 0.502 | 0.778 | 2 EOS, 1 length |
| LinkedIn | D | 0.510 | 0.852 | 2 EOS, 1 length. Two incomplete endings. |
| LinkedIn | E | 0.410 | 0.778 | 1 EOS, 2 length |
| LinkedIn | F | 0.445 | 0.852 | 2 EOS, 1 length |
| LinkedIn | G | 0.473 | 0.926 | 1 EOS, 2 length. Style past the 0.05 guard. |
| LinkedIn | H | 0.555 | 0.546 | 3 EOS. The pair lost both the style and the topic of E and F. |
| LinkedIn | I | 0.382 | 0.926 | 2 EOS, 1 length. One dangling function word. |

Historical placeholder controls, which do not name the title, scored topic coverage 0.120 on X and 0.194 on LinkedIn. Two of three historical X posts and all three historical LinkedIn posts ended on EOS. That control shows the trained stop behavior. It is not an on-topic application result.

## Interactions

C and D each raised X topic coverage without moving style by more than 0.05, so the rule selected both. Together they produced one post with topic coverage 0, one short post with style distance 0.783, and one post that still hit the ceiling. The combination was worse than either piece.

E and F each raised LinkedIn topic coverage with a style movement below 0.05. Together, style moved from 0.403 to 0.555 and topic fell from 0.648 to 0.546. The full stack I, which also includes the task note, format profile, persona, and style examples, had the best LinkedIn style on the panel, 0.382, and topic coverage 0.926. One of those three posts stopped on a dangling function word at 768 tokens. The prompt was about 1,000 tokens.

Blog fine-tuning alone had the best topic coverage and a style distance that only the weak task-note fallback beat, and that beat was 0.048, under the 0.05 rule. Style examples were the worst blog condition. The full blog stack could not hold retrieval inside 768 tokens, and the one draft that still had an 8-word overlap had already dropped the factual and LightRAG blocks.

Repetition stayed at or near zero. Seventeen drafts contained a URL. Training posts use short links, so a URL alone is not scored as a failure. No special-token leak was in those matches. Perspective distance got worse when blog task notes or format text were added. Those moves are in the CSV.

## Budget

The stored file has 105 rows. Ninety-eight are new drafts. Four reuse EOS drafts from the inference closeout, and three blog H rows reuse the matching B drafts. No quality call aborted for memory. No weights were trained.
