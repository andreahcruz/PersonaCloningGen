# Combined architecture pilot

The same eight titles and the same system placement. The system message stacks four labeled sections: persona, format, deduplicated dense and LightRAG passages, and source-supported relationships when they fit. The user message is only the original instruction. Nine overlapping hits and seven relationship blocks were removed before generation so the prompt stayed within 2,048 tokens. Eight new drafts.

| Arm | Full style | Perspective | Topic | Words | Incomplete | Length stops | Number overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| FT only | 0.527 | 0.515 | 0.859 | 898 | 2 | 0 | n/a |
| Persona | 0.590 | 0.651 | 0.819 | 637 | 0 | 0 | n/a |
| Format | 0.654 | 0.550 | 0.919 | 1,098 | 0 | 1 | n/a |
| Dense | 0.622 | 0.474 | 0.751 | 858 | 2 | 1 | 0.276 |
| LightRAG | 0.595 | 0.560 | 0.898 | 1,150 | 1 | 1 | 0.448 |
| Combined | 0.653 | 0.605 | 0.882 | 1,778 | 1 | 4 | 0.460 |

The combined drafts do not continue a retrieved passage, and none copied 8 words. Topic coverage sits between LightRAG and fine-tuning alone. Number overlap matches LightRAG rather than rising further. Full-article style is about as far from the author as the format arm, and farther than every other single arm except format. Perspective is worse than fine-tuning alone, dense, format, and LightRAG. It is better than persona alone.

Four of the eight combined drafts stopped at 4,096 tokens: `development:00`, `04`, `06`, and `07`. `development:06` is also high-confidence incomplete, ending on a dangling function word. The largest sequence is 6,039 tokens. That is an output-cap interaction, not a memory failure. Mean length rose to 1,778 words, above every individual arm.

The combination does not add the individual movements. Dense had the closest perspective, and that advantage disappeared in the stack. LightRAG's topic and number-overlap readings are about what the stack keeps. The format arm's length pressure shows up as four output caps. Persona is the weakest perspective result, and the stack remains well above the fine-tuning-only perspective distance.

This is an eight-title development comparison. It does not justify a full factorial search.
