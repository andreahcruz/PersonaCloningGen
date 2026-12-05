# Comparison manifest

The 30-topic file is the existing comparison benchmark. It has known training-family exposure (TASK-002, DEC-012). It is not an untouched final test.

## Existing cells, reused

These rows were not regenerated or rescored.

| Arm | Cells | Source |
| --- | ---: | --- |
| base_retrieval_off | 120 | `docs/evaluation/examples/data/architecture/kevin_base_llama31_rows.jsonl` |
| base_dense_retrieval | 120 | `docs/evaluation/examples/data/architecture/colab_personarag_seed42_rows.jsonl` |
| relabel_retrieval_off | 120 | `docs/evaluation/examples/data/relabel_rag_off_rows.jsonl` |
| relabel_dense_retrieval | 120 | `experiments/EXP-20261005-003-relabel-rag-final/metrics/rows.jsonl` |

The base-plus-dense arm is train-only dense retrieval on the unmodified model. It is not an implementation of the PersonaRAG paper. The LightRAG F-REL arm is a graph hybrid, not ontology-grounded retrieval. Its published scores stay in the Model F handoff and are not recomputed here.

## Missing cells

| Arm | What it is | Status |
| --- | --- | --- |
| A | Base Llama 3.1 8B Instruct, structured persona prompt from `generate.py`, retrieval off | generated, 120 cells |
| B | Checkpoint 250, historical one-line prompt, retrieval off | generated, 120 cells |
| C | Checkpoint 250 plus the historical v1 train-only index, top 4, atomic evidence | generated, 120 cells |

## Not used

- The 24-prompt November suite is a different prompt set and is not copied into this panel.
- The staged adapter from EXP-20261114-003 is not a candidate.
- `rag_active.json` currently selects v2. Arm C uses v1 explicitly.
