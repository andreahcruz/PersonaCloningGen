# Historical architecture evidence

These rows are recovered measurements. They are not one panel and they are not one metric. A style distance from the 30-topic October panel is not the train-owned distance from the later three-title panel, and neither is a Qwen writing score. PersonaRAG has no scored run in this repository. Negative retrieval results on checkpoint 250 and pass 2 are evidence about those generators, not a proof that retrieval cannot help a model trained to read context.

The pass-2 directory hash checked by this campaign is `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`.

## Thirty-topic panel, October budgets

Source: `experiments/EXP-20261114-004-architecture-panel/ARCHITECTURE_COMPARISON.md`. Style n=90. Task n=120. Budgets include a 768-token blog cap, so checkpoint 250's low completion is mostly that cap. Judge: `qwen2.5:14b`. The 30 topics overlap training families.

| Architecture | Adapter | Components | Style | Perspective | Task | Completion | Writing | Grounding |
|---|---|---|---:|---:|---:|---:|---:|---|
| Base, retrieval off | none | instruction | 1.043 | 0.998 | 0.743 | 0.375 | 3.578 | n/a |
| Base + dense | none | train-only dense | 0.906 | 0.812 | 0.725 | 0.592 | 3.599 | 1.000 (n=100) |
| Structured persona prompt | none | persona prompt | 0.892 | 0.828 | 0.731 | 0.267 | 3.514 | n/a |
| October relabel | relabel QLoRA | no retrieval | 0.750 | 0.776 | 0.701 | 0.658 | 3.000 | n/a |
| Relabel + dense | relabel QLoRA | train-only dense | 0.805 | 0.812 | 0.709 | 0.700 | 2.896 | 0.994 (n=108) |
| Checkpoint 250 | multitask SFT step 250 | no retrieval | 0.568 | 0.634 | 0.708 | 0.133 | 3.219 | n/a |
| Checkpoint 250 + dense | same | same v1 index | 0.694 | 0.714 | 0.675 | 0.458 | 3.182 | 0.996 (n=101) |

Dense retrieval moved checkpoint 250 farther from the author by +0.126 style, CI [+0.084, +0.174], and lowered task adherence. It did not separate the two adapters on grounding. Relabel-plus-persona and relabel-plus-LightRAG were not arms in this file. LightRAG F-REL remains the Model F handoff: 120 cells, Qwen judge, completion 0.700, format 0.967, copying 1.000, grounding pass 0.817, eligible rows 67. That is not a style distance.

## Pass 2 and the later development panels

DEC-035 selected multitask DPO pass 2 on the consumed 64-family panel. Mean full-article style improvement versus checkpoint 250 was −0.0496 [−0.0746, −0.0256], compared with −0.0328 for the original 12-pair DPO and −0.0303 for full-blog DPO pass 1. The interval versus the 12-pair adapter includes zero. Pass 3 left the shortlist after the deterioration audit. These deltas are not the absolute distances in the table above.

EXP-20261201-001, three development titles, pass 2, train-owned style distance, lower closer:

| Medium | FT only | Format profile | Persona slice | Dense | LightRAG | Style examples | Full stack that fit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blog | 0.594 | 0.678 | 0.571 | 0.626 | 0.573 | 0.785 | 0.649 |
| X | 0.390 | 0.385 | 0.405 | 0.428 | 0.421 | 0.445 | 0.383 |
| LinkedIn | 0.403 | 0.502 | 0.510 | 0.410 | 0.445 | 0.473 | 0.382 |

Blog style examples were the worst blog cell. The blog full stack dropped factual and LightRAG text to fit 768 prompt tokens. X posts usually hit the 256-token ceiling. LinkedIn's full stack had the best LinkedIn style and topic on this three-title panel and was not adopted. No cell cleared the pre-registered paired margin over fine-tuning alone.

DEC-040, one fresh company: the base model stated a changed ARR. Checkpoint 250, DPO pass 1, and pass 2 replaced it. Direct tokenization did not remove the gap. DEC-041: a fresh joint LoRA at 1e-4 for 40 steps stated the ARR by repeating its training sentence, and its plain-blog style mean was 1.282 against pass 2 at 0.927 on three truncated prompts. It was not promoted. That run had no retrieval rows.

## What this campaign reuses

Keep pass 2, checkpoint 250, the relabel adapters, and the indexes untouched. Reuse the train-only medium profiles, the direct chat template for a new adapter, the historical double-BOS path for pass 2, and the 2048-token training length that stayed inside the card. Do not repeat equal per-example loss, the 24-sentence capability set, or another repair that starts from pass 2. Do not treat the retrieval losses above as a reason to skip a later test on a model that was trained to use context. They are a reason not to spend the first training budget on a dense or LightRAG row that the authentic target does not actually use.
