# Method fidelity

Use these labels in `result.json` field `implementation_fidelity`.

| Label | Meaning |
|---|---|
| `paper` | The paper's algorithm, model, and data construction were followed. The corpus may still be Lemkin if the paper's corpus cannot be used, and that limit is written down. |
| `adapted` | A named part of the paper was changed for this project. |
| `project_only` | The idea is local. It must not use the paper's name as the result label. |
| `blocked_missing_asset` | A required paper, string, weight, or annotation is absent. |
| `not_a_reproduction` | Default for smoke records. |

Rules that have already been confused in this repository:

- APR is a paraphrase transform. A model trained on something else is not APR.
- `persona_pipeline/jobs/persona_rag.py` and dense `lemkin_train_only` are not PersonaRAG.
- LightRAG F-REL is not ontology retrieval.
- `EXP-20261122-001` did not train the RAGs-to-Style Flan-T5 model.
- `EXP-20261122-002` did not run Chen's prompts.
- A planning step is not LOGIC. A rewrite loop is not PerFine.
- The one-line prompt is not a style-eliciting decoder.

Auxiliary models that must be named before a run can be called faithful:

| Method | Extra dependency |
|---|---|
| M-RAGS-STYLE | Wegmann style encoder; Flan-T5 only for the training half |
| M-LIGHTRAG | LightRAG 1.5.7, an embedding model, and a graph built from train documents |
| M-ELICIT | Style-vector decoder and the 1,010-feature inventory |
| M-PERSONARAG | The paper's agent models, which may be the same generator called in more than one role |
| M-APR | A paraphraser, then optional SFT. The paraphraser is not the result by itself. |
| M-CHEN-PROMPT | None beyond the generator, after the prompt strings exist |
| M-ZEROSTYLUS | None beyond the generator, after the templates exist |
| M-ONTOLOGY | Admitted claim store. Not a second LLM by itself. |
| M-LOGIC | Unknown until the paper is identified |
| M-PERFINE | Unknown until the paper is identified |
