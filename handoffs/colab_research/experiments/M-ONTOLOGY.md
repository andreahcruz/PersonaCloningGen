# M-ONTOLOGY — Ontology-grounded claim retrieval

Legacy handoff number 21. Canonical id: `M-ONTOLOGY`.

## Research context

- No ontology-RAG method PDF is registered. Survey item `[117]` only names OG-RAG. The project design is `docs/architecture/ONTOLOGY_PLAN.md`, DEC-013, and `docs/architecture/ONTOLOGY_HANDOFF.md`.
- Mechanism: typed claims admitted from train-owned documents, then retrieved as claims. A LightRAG graph is not this store.
- Hypothesis: admitted claims improve October claim support relative to dense passage retrieval without changing style by topic overlap alone.

## Current status

- Registry status 2. ONT-01 contracts are tested. `EXP-20261108-004` has five pending candidates, zero admitted documents, and zero real assertions.
- ONT-02 through ONT-06 are not authorized implementation tasks.
- Reusable: `host_finetune/ontology_contract.py` and the ontology tests. Nothing is retrievable yet.

## Implementation

- Do not start extraction in this package. The next scientific step is human admission of the five pending candidates, then store and retrieval exits described in `docs/architecture/ONTOLOGY_HANDOFF.md`.
- A paper-faithful OG-RAG system is not specified locally. If that paper is added later, implement it under a new method id. Do not rename ONT-01 to OG-RAG.
- Colab can run the existing contract tests on CPU. It cannot evaluate retrieval until admitted claims exist.
- Initialization: not applicable until a generator experiment is authorized. Checkpoint 250 is not an ontology.

## Evaluation

- Baselines, after admission: no retrieval, and dense train-only passages.
- Metrics: October claim labels. Unsupported claims stay `not_established`. Topic overlap is not support.
- Ablations: claims alone versus claims plus source spans.
- Failure: indexing unadmitted blogs, or reporting LightRAG as ontology RAG.
- Improvement: cannot be claimed with zero admitted documents.

## Completion criteria

- Working implementation of retrieval waits on a non-empty admitted store.
- This handoff's valid action is a CPU contract check plus a written admission gap. That action is not a retrieval result.
- Submit the contract-check log. Do not write claims into the ONT-01 experiment directory.
