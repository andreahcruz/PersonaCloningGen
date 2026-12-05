# M-PERSONARAG — User-centric retrieval agents

Legacy handoff number 18. Canonical id: `M-PERSONARAG`.

## Research context

- Paper: Saber Zerhoudi and Michael Granitzer, PersonaRAG. Local path: `docs/research/papers/[044] Zerhoudi 2024 - PersonaRAG.pdf`. Manifest SHA-256 `20c2e8ecd6ad4857b568745222e1fe070f10f31db95702ac8cc7e58eba4326ff`. The manifest notes a local v2 dated 15 Jan 2026.
- Mechanism: user-centric agents adapt retrieval and generation from interactions. The paper's reported task is QA, not blog style.
- Hypothesis: an agent loop that updates retrieval from Lemkin interaction history changes October style or claim support relative to retrieval off. That transfer is an adaptation and must be labeled.

## Current status

- Registry status 1. `persona_pipeline/jobs/persona_rag.py` is a vocabulary rerank. The registry and the research review both say it is not this paper.
- Dense retrieval (`M-DENSE`, `lemkin_train_only`, 21,193 documents) is also a different system.
- No PersonaRAG agent loop, memory store, or QA evaluation exists here.

## Implementation

- Read the paper's agent loop before writing code. Implement the agents as separate roles with a logged interaction state.
- Practical adaptation: restrict the document pool to train-owned ids from the family split. Never retrieve the 32-topic test or the gold-family exclusions.
- Do not call `persona_rag.py` as the method. A Colab port may use an embedded Chroma collection or a FAISS index built in the session. It must not call the workstation Chroma server.
- Initialization: the paper does not start from checkpoint 250. Use the Llama 3.1 base snapshot unless the question is "do these agents help the retained adapter."
- Compute: agent calls on a free-tier GPU. Index construction for 21,193 documents may exceed a free session; start from a declared train subset and record the subset hash.

## Evaluation

- Baselines: retrieval off; existing dense train-only retrieval as a named control, not as PersonaRAG.
- Metrics: October style and claim labels when retrieval is on. The paper's QA metrics stay in a separate table.
- Ablations: one agent versus the paper's full loop; frozen history versus updated history.
- Failure: reporting the vocabulary rerank or Model E as PersonaRAG.
- Improvement: a paired validation difference against retrieval off, with the agent trace saved per example.

## Completion criteria

- Working: a run log shows each agent step and the retrieved train ids.
- Valid experiment: fidelity `paper_agent_loop` or `adapted_blog_transfer`, October scores, and an explicit statement that `persona_rag.py` was not the system.
- Submit traces, retrieved ids, and `result.json`.
