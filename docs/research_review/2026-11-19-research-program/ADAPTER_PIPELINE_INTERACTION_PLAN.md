# Adapter × pipeline interaction plan

No arm in this file is authorized to run. The unused blog test sample is not in the pilot.

## What exists

| Component | Status | Evidence |
| --- | --- | --- |
| Base Llama 3.1 8B Instruct, retrieval off | Measured, 120 cells | `EXP-20261114-004` style 1.043 |
| Structured persona prompt, no adapter | Measured | Same experiment, style 0.892. Prompt from `generate.py` |
| Checkpoint 250, retrieval off | Measured | Style 0.568. Hash `11af8df6…` |
| Checkpoint 250 + train-only dense | Measured | Style worse by +0.126 [+0.084, +0.174]. Claim support 0.996 on 101 cells. Index `lemkin_train_only`, 21,193 documents, top 4, `nomic-embed-text` |
| October relabel ± dense | Measured | Style 0.750 off, 0.805 with dense |
| Base + dense | Measured | Style 0.906. Closer than the base, still worse than checkpoint 250 |
| Seed 43 | Measured retrieval off on a different suite | No retrieval cross |
| Blog-only step 215 (`EXP-20261118-001`) | Measured retrieval off on 32 blogs | No retrieval cross. Closest fresh blog run; not promoted |
| Three-epoch step 429 | Measured on those 32 | Citation rate worse. Weaker candidate than step 215 |
| Raw-text adapters | Measured retrieval off on the 30-topic file | Much farther on style. Not crossed with RAG |
| All-blog adapter | Held-out blogs only | Trained on validation and test text in its file. Exclude from any pool that those splits touch |
| LightRAG F-REL | Measured on the relabel adapter, partial graph, 2,713/13,140 documents | Not crossed with checkpoint 250 |
| `persona_rag.py` | Code exists | Not the scored arm. Not the Zerhoudi paper |
| Style-exemplar retrieval | Not implemented | RAGs to Style is a paper, not a run |
| Activation steering | Not implemented | |
| Post-hoc ranker of candidates | Not a measured selector | October utility is often null because writing calibration fails |
| Demo `generate.py` / `backend/main.py` | Older path, `lemkin_content` | Not the measured checkpoint-250 path |

## Does ranking already reverse?

On the 30-topic panel, **no measured pipeline puts a weaker model ahead of checkpoint 250 on style.** Order of style distance, lower better: checkpoint 250 off (0.568), relabel off (0.750), relabel+dense (0.805), structured prompt (0.892), base+dense (0.906), base off (1.043). Checkpoint 250+dense is farther than checkpoint 250 off by 0.126, and the comparison table still has it closer than relabel+dense by 0.112.

The interaction is real and smaller than a reversal: dense retrieval **helps the base and hurts both finetuned adapters**. A model that looks worse with retrieval off can look less worse with retrieval on, and still not pass the leader. Seed 43, step 215, and the raw-text adapter are the open cells. The raw-text adapter's writing-quality gain in `EXP-20261116-001` is the most plausible reversal candidate, and it is also the one most likely to copy retrieved text. It enters the pilot only as a single extra column if the four-adapter core ties, not as a default.

## Pilot that can change the decision

**Pool.** 12 development prompts, frozen before generation: 4 blog titles from families absent from the 4,000-visit file and from the all-blog training manifest, 4 LinkedIn prompts with different topic strings, 4 X prompts with different topic strings. Draw blogs from the recovered held-out list already used in `EXP-20261117-008` only if the prompt family was not in checkpoint 250 or seed 43 or step 215 training. If that intersection is thin, use TASK-002's 24 development questions for the non-blog rows and four unused families from the 018-001 validation list for blogs. Do not use the 018-001 test file.

**Adapters.** Base. Checkpoint 250. Seed 43. Blog-only step 215 (`2f1fa700…` from `EXP-20261118-001` selected-checkpoint note). Same decoding seed rule as `EXP-20261114-004` (`42 + topic*4 + medium`) so the new blog-only and seed-43 cells are the only new weights.

**Pipelines, identical evidence across adapters.**

1. Retrieval off, one-line prompt.
2. Factual: the same `lemkin_train_only` v1 query, top 4, with a hard filter that drops any hit whose source family or near-duplicate (trigram cosine ≥ 0.80) matches the prompt's family. Log document IDs.

Style exemplars are phase 2, and only for the two best off-retrieval adapters: k=1 same-medium train document, family filter as above, placed in a separate block from any factual hits. Do not run the 4×3 grid.

**Isolation, then a bounded decode tweak.** Phase 1 uses one prompt template and one budget (blog 800, LinkedIn 320, X 120 new tokens). Phase 2, if two finalists remain, allows each finalist one pre-registered decode change (budget or a URL logit ban), chosen without looking at the other finalist's outputs. That is the "equal bounded optimization." It is not a search.

**Interaction report.** For each format, a paired difference of (adapter A − adapter B) under pipeline 1 and under pipeline 2, plus the difference of those differences. A reversal is a sign change of the adapter gap whose interval excludes zero. With n=4 per format the interval will be wide. The pilot is powered for a gap on the order of the already observed 0.13–0.25, not for a 0.05 style gap. If nothing reverses at that size, stop. Do not grow the grid.

## Safeguards

- Never retrieve the article that is the generation target.
- Preserve raw text, token ids, and the retrieval id list.
- Copying a retrieved span is a failure even if claim support is high.
- All-blog weights stay out.
- F-REL stays out of the pilot until dense retrieval shows a sign change. Adding a partial graph on top of a null dense result does not isolate the graph.
- Gold 30-topic file is not this pilot. It has training-family exposure and has already ranked checkpoint 250.

## What a reversal would mean

If seed 43 or step 215 is worse retrieval-off and better with the filtered index, checkpoint 250 is the best standalone writer and the wrong default inside a factual mode. The product then has two modes, which `EXP-20261114-004` already recommended for checkpoint 250 itself. The new information would be which weights occupy the factual mode.

If the gap never changes sign, the overlooked interaction is smaller than the adapter gap, and the next spend is training-side conditioning, not another retrieval stack.
