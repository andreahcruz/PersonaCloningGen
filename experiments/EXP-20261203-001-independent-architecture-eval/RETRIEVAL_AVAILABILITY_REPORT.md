# Retrieval availability

The 540 planned cells are 495 saved valid generations and 45 missing-retrieval cells. There is no pending cell, no duplicate saved key, and no generation that failed after a prompt was submitted. The 45 missing cells are recorded in `raw/missing.jsonl` with the reason that the required context was absent. They are not counted as attempted writing failures, and they are not filled with zeros.

## Where the notes were missing

Dense retrieval, collection `lemkin_train_only`, had no eligible train-only excerpt for two architecture-subset requests: `x-2987708` and `linkedin-2987805`. Those two requests are missing for every arm that required the shared dense note: base G, pass 2 D, and step 735 E. That is 6 cells.

The stored LightRAG catalog missed all 10 architecture-subset blogs. It also missed `x-2987706`, `x-2987708`, and `linkedin-2987805`. The blog misses remove base H blogs (10), routed J blogs (10, all pass 2), and routed L blogs (10, all pass 2). The social catalog misses remove the remaining LightRAG cells on H, J, and L. Catalog lookup was not changed, and the index was not rebuilt.

PersonaRAG returned a note for all 30 architecture-subset requests. The persona-profile arm and the guidance arm also had notes for every planned cell.

| Component | Requests with a note | Requests without a note | Cells saved | Cells withheld |
| --- | --- | --- | --- | --- |
| No context, arms A–C | 90, by design | 0 | 270 | 0 |
| Shared dense note | 28 of 30 | 2 of 30 | 84 | 6 |
| Persona profile or guidance | 30 of 30 | 0 | 60 | 0 |
| PersonaRAG rewrite and rerank | 30 of 30 | 0 | 30 | 0 |
| LightRAG catalog | 17 of 30 | 13 of 30 | 51 across H, J, and L | 39 |

Context actually supplied is the frozen excerpt in `metrics/frozen_context.json` for the saved context arms. Context omitted is the 45-cell missing ledger. Nothing was compressed to force a missing note into the prompt. One pass 2 dense blog still reached 3,937 generated tokens because the note consumed part of the 4,096-token total.

## Copying and use

An eight-word overlap with the supplied note was found in 4 saved drafts: 2 pass 2 dense blogs, 1 base LightRAG X draft, and 1 base PersonaRAG LinkedIn draft. That check is mechanical. It is not a judgment that the draft answered from the note.

A separate used, ignored, or contradicted code was not assigned to each context draft. Retrieval coverage is therefore reported on its own. Conditional writing metrics for the saved context cells are in `INDEPENDENT_ARCHITECTURE_COMPARISON.md`. Missing notes are excluded from those denominators.

The complete stack is unavailable for every architecture-subset blog, because the stack requires the LightRAG note and the catalog missed all 10. On the social requests where the stack did fit, it did not raise joint success over step 735 alone.
