# Individual component pilot

Eight development titles, chosen before generation: the four smoke titles, then the lowest remaining id in each format until conventional and Dear SaaStr each had four. The ids are `development:00`, `01`, `04`, `06`, `07`, `08`, `09`, and `22`. Seeds and the fine-tuning-only drafts are the stored ceiling-4096 panel rows. The other four arms are new. Placement is the system message from DEC-036. Decoding and the adapter are unchanged. No retrieval hyperparameter was swept.

Lower style and perspective distances are closer to the reference profile. n=8 is a pilot.

| Arm | Full style | Fixed 200 | Fixed 400 | Perspective | Topic | Words | Incomplete | Length stops | Copied 8 words | Citation-like | Number overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FT only | 0.527 | 0.641 | 0.541 | 0.515 | 0.859 | 898 | 2 | 0 | 0 | 2 | n/a |
| Persona | 0.590 | 0.720 | 0.553 | 0.651 | 0.819 | 637 | 0 | 0 | 0 | 2 | n/a |
| Format spec | 0.654 | 0.699 | 0.590 | 0.550 | 0.919 | 1,098 | 0 | 1 | 0 | 0 | n/a |
| Dense | 0.622 | 0.760 | 0.601 | 0.474 | 0.751 | 858 | 2 | 1 | 1 | 2 | 0.276 |
| LightRAG | 0.595 | 0.716 | 0.560 | 0.560 | 0.898 | 1,150 | 1 | 1 | 0 | 0 | 0.448 |

The two fine-tuning-only incomplete drafts are `development:09` and `development:22`, which were already in the high-confidence-incomplete stratum of the diagnostic subset. They stopped on EOS. The diagnostic remains descriptive.

Persona moved perspective from 0.515 to 0.651 and shortened the drafts. It did not continue a passage. Topic coverage dipped. This matches the earlier four-title smoke, where the persona summary shifted one answer.

The YAML format spec, not the shorter smoke note, raised topic coverage to 0.919 and mean length to 1,098 words. Full-article style moved the farthest of the single arms, to 0.654. `development:04` hit the 4,096-token cap. Fixed-length style also moved away from the author. The spec's 600–1,000 word target was not part of pass-2 training.

Dense retrieval was the only arm whose perspective moved closer, 0.474 versus 0.515. Topic coverage fell to 0.751. One draft, `development:22`, shared a 10-word span with a retrieved passage. `development:08` hit the output cap. `development:00` and `development:09` are high-confidence incomplete. Every kept hit was train-split and outside the title's group. The collection count was 21,193. The catalog records no populated duplicate-family ids, so exclusion was the target group only.

LightRAG hybrid queries used the F-REL settings on a copy of `storage_expand_v1_snapshot`. All eight queries returned four train-owned hits and an accepted relationship block. No kept hit was the target group. Topic coverage rose to 0.898. Number overlap with the retrieved text was 0.448, higher than dense. No 8-word copy was recorded. Style and perspective both moved away from the author. The relationship block was dropped on five prompts because it would have pushed the prompt past 2,048 tokens. `development:07` hit the output cap and is high-confidence incomplete.

No component was unavailable. No arm improved full-article style over fine-tuning alone. Repetition of 8-word spans stayed near zero in every arm.
