# M-LIGHTRAG — Graph retrieval

Legacy handoff number 20. Canonical id: `M-LIGHTRAG`.

## Research context

- Paper: Guo et al., LightRAG. Local path: `docs/research/papers/[113] Guo 2025 - LightRAG Simple and Fast Retrieval-Augmented Generation.pdf`. Manifest SHA-256 `bd72eebf611df1366b251c16ce4eac7aac699e519783c586feb2c5c43899347a`.
- Mechanism: graph retrieval with local and global queries. Project profile F-REL adds a source-word check before relationship lines can support a claim. DEC-010 says this graph is not an ontology.
- Hypothesis for a future cross: F-REL context changes October claim support or style for checkpoint 250 relative to retrieval off. That cross has not been run.

## Current status

- Registry status 5 for F-REL on the October relabel adapter. Official numbers live in `results/model-f-handoff-v1`. The research review records a partial index, 2,713 of 13,140 eligible documents, 27,797 nodes, and 47,897 edges.
- Local graph directories exist at `artifacts/lightrag/model_f/storage` and `artifacts/lightrag/model_f/storage_expand_v1`. They are not in this handoff zip. Query code in `host_finetune/lightrag_backend.py` expects LightRAG 1.5.7 and, historically, a local Ollama model `llama3.1:latest` plus `nomic-embed-text`.
- Checkpoint 250 has not been crossed with this index. The October adapter weights were not found in the workspace during packaging.

## Implementation

- Continue indexing only from train-owned documents. Do not add held-out blogs to the graph.
- Colab port: export `graph_chunk_entity_relation.graphml` or the LightRAG working directory and query it with the LightRAG package in the notebook. Replace Ollama with a Hugging Face extract/embed model and record that substitution. Do not claim the substitution is F-REL until the same source-word check is applied.
- A coverage check counts indexed document ids against the eligible train list before any new generation.
- Compute: a partial graph query can fit a CPU session. Rebuilding the graph does not fit free-tier Colab. Generation of a checkpoint-250 cross needs a GPU and the exported adapter.
- Initialization: F-REL's measured profile used the October adapter. A checkpoint-250 cross is a new experiment, not a rerun of Model F.

## Evaluation

- Baselines: retrieval off on the same generator; dense train-only retrieval as a named control.
- Metrics: October claims when retrieval is on, plus index coverage. Style remains the October distance.
- Ablations: naive versus hybrid mode; relationship lines on versus off.
- Failure: treating F-REL as an ontology result, or as a checkpoint-250 result.
- Improvement: a new registered run. The existing F-REL table stays the October-adapter result.

## Completion criteria

- Working: a coverage report with indexed ids and a query that returns passages without calling the workstation.
- Valid experiment: generator, graph hash, mode, and October scores recorded together.
- Submit the coverage file, query log, and `result.json`. Do not overwrite `results/model-f-handoff-v1`.
