# Optional component status

Dense retrieval and LightRAG stay separate. Neither is the default for checkpoint 250. A successful retrieval call is not a writing-quality result.

## Dense retrieval

`host_finetune/output/chroma_lemkin_train_only`, collection `lemkin_train_only`, was counted in this task with the training environment’s `PersistentClient`. The count is 21,193. The older 21,194 figure remains the 2026-10-04 exit log, not this count.

`EXP-20261119-001` measured a style penalty when frozen dense notes were added to checkpoint 250 and to the other adapters in that matrix. Dense retrieval therefore stays off unless a caller names it. This task did not run a new dense generation.

## LightRAG

The default store `artifacts/lightrag/model_f/storage` is 3 documents and 3,872 catalog bytes. It was not queried. It is not the working corpus.

The expanded store `artifacts/lightrag/model_f/storage_expand_v1` was not rebuilt. `EXP-20261121-003` recorded, and this task did not contradict:

- 13,140 eligible documents
- 13,132 selected
- 2,713 completed graph documents
- 10,269 pending
- 5 permanent failures, 153 interrupted, 163 deferred
- 27,797 nodes and 47,897 edges on the loaded partial graph
- catalog 2,871 rows and 12,382,724 bytes

One bounded hybrid query from that experiment returned status `success`, two evidence hits, and five relationships. A later 64-token checkpoint-250 sample used only those saved excerpts, with dense retrieval off, and was labeled `lightrag_not_validated_for_checkpoint_250`. This task did not issue a second live query and did not finish the pending documents.

Official Model F is F-REL on the relabel adapter, recorded in `results/model-f-handoff-v1`. F-SOURCE is a prompt and rendering profile. Neither is checkpoint 250, and neither is this partial expanded graph.

## Legacy Ollama collection

`POST /generate` with `backend=ollama` reached the legacy path and failed with HTTP 502: `Collection 'lemkin_content' does not exist.` The response is an error detail. It does not set `is_checkpoint_250`. The checkpoint-250 adapter was not substituted. The collection was not created or pointed at `lemkin_train_only`.

## Integrated generation

The only evidence that selected LightRAG excerpts can reach checkpoint 250 is the 64-token smoke in `experiments/EXP-20261121-003-end-to-end-readiness/raw/lightrag_generation.json`. Dense notes and LightRAG excerpts were not combined.
