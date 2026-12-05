# Experiment assignments

The numeric ids from an earlier handoff are not the registry ids. Use the `M-*` id in code, filenames, and results.

| Legacy number | Canonical id | Method | Smoke entry |
|---:|---|---|---|
| 8 | M-APR | Authorial perspective reframing | prepared: prompt render only |
| 16 | M-ZEROSTYLUS | Zero-shot templates | blocked: templates not extracted |
| 18 | M-PERSONARAG | User-centric agents | blocked: vocabulary rerank is a different system |
| 19 | M-RAGS-STYLE | Wegmann centroid retrieval | blocked as a full paper run; ranking pilot already measured |
| 20 | M-LIGHTRAG | Graph retrieval | blocked for a checkpoint-250 cross; F-REL is historical |
| 21 | M-ONTOLOGY | Ontology claims | blocked: zero admitted documents |
| 26 | M-CHEN-PROMPT | Chen prompt arms | blocked: prompt strings absent from arXiv v1 |
| 27 | M-ELICIT | Decoder-written style prompts | blocked: decoder and feature inventory absent |
| 28 | M-LOGIC | Unidentified planning paper | blocked: no PDF |
| 29 | M-PERFINE | Unidentified refinement paper | blocked: no PDF |

## Checklist

- [ ] `verify_package.py` prints the adapter hash.
- [ ] `00_setup.ipynb` imports `october-2026.v1`.
- [ ] `01_load_checkpoint250.ipynb` records CUDA true or `UNVERIFIED`.
- [ ] `02_retrieval_eval_smoke.ipynb` ranks the synthetic sentences.
- [ ] M-APR: read the method page, keep the prompt import, do not train on unreviewed paraphrases.
- [ ] M-ZEROSTYLUS: extract templates before any generation.
- [ ] M-PERSONARAG: implement the paper's agents; do not call `persona_rag.py` the reproduction.
- [ ] M-RAGS-STYLE: keep `EXP-20261122-001` as a ranking pilot; Flan-T5 is still unrun.
- [ ] M-LIGHTRAG: export a graph before a Colab query; do not call it ontology RAG.
- [ ] M-ONTOLOGY: stop at the admission gap.
- [ ] M-CHEN-PROMPT: obtain the missing figure, table, and appendix before drafting.
- [ ] M-ELICIT: obtain the decoder before drafting.
- [ ] M-LOGIC: obtain the paper before any planner code.
- [ ] M-PERFINE: obtain the paper before any refinement code.
- [ ] Every real run uses a new output directory and null metrics until the October scorer runs.
- [ ] No run reads the 32-topic test to make a choice.

Shared baselines and per-method controls are in each `experiments/M-*.md` file. The default control is checkpoint 250 with retrieval off.
