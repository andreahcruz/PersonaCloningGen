# Project context

The project studies whether generated Jason Lemkin / SaaStr text moves toward the author on the October 2026 persona measures.

The retained generator is a Llama 3.1 8B Instruct QLoRA adapter at global step 250. Identity, data, and limits are in `BASELINE_MODELS.md` and `AUDIT.md`.

Two evaluation files are easy to confuse:

| File | Role |
|---|---|
| `data/openai_ft/lemkin_gold_eval.jsonl` | 30-topic architecture benchmark. Known training-family exposure. Not regenerated. |
| `experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl` | 32-topic blog test. Spent in `EXP-20261121-008`. Closed. |

Held-out pooled style in that spent run was 1.858 for the base model and 0.760 for checkpoint 250. Paired style was -1.098 with interval [-1.254, -0.944]. Paired perspective was -0.156 with interval [-0.261, -0.050]. Topic coverage did not show a pooled loss. Logical coherence and factual attribution were unresolved. Those figures are historical measurements of that run. They are not a target to tune against.

Official Model F is profile F-REL in `results/model-f-handoff-v1`, on the October relabel adapter, not on checkpoint 250.

Ontology retrieval is not implemented. LightRAG is not the ontology.
