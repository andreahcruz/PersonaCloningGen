# LightRAG live query audit

The default store and the expanded store were counted before any query. The default store was not queried. LightRAG is not enabled in the demonstration.

## Stores

| Store | Catalog rows | Catalog bytes | Used |
|---|---:|---:|---|
| `artifacts/lightrag/model_f/storage` | 3 | 3,872 | No. This is not a working full corpus. |
| `artifacts/lightrag/model_f/storage_expand_v1` | 2,871 | 12,382,724 | Yes, one bounded query. |

`reports/indexing_summary.json` for the expanded store says 13,140 eligible documents, 13,132 selected, 2,713 completed graph documents, 10,269 pending, 5 permanent failures, 153 interrupted, and 163 deferred. The measured graph loaded for the query had 27,797 nodes and 47,897 edges, matching that summary. The selection file describes a blog-only expansion on a mixed-media seed. This is a partial index: 2,713 completed documents out of 13,140 eligible.

The query path is the existing F-SOURCE shape: hybrid mode, `only_need_context=True`, local Ollama, `llama3.1:latest` for keywords, `nomic-embed-text` for embeddings, LightRAG 1.5.7 as recorded in the index summary. It does not replace official Model F. Official Model F is F-REL on a different adapter.

## Query

Question: “What should a founder check before making the first sales hire?”

The call returned status `success`, 2 evidence hits, and 5 accepted relationships. The hits are source ids `gd_6056979fb658f8547f535b87` (1,571 characters) and `gd_c75af687e9a8e78065ced9f2` (1,745 characters). The raw record is `raw/lightrag_query.json`. Vector search reported 0 vector chunks in the first raw-result line and then selected entity- and relation-linked chunks. That is a property of this partial graph, not a second corpus.

## Generation smoke

`config/lightrag_generation_smoke.py` did not query again. It passed the two saved excerpts to checkpoint 250 with dense retrieval off. The prompt was 925 tokens, the sample stopped at the 64-token cap, retrieval was `lightrag`, and the validation label was `lightrag_not_validated_for_checkpoint_250`. The record is `raw/lightrag_generation.json`.

This shows the expanded store can answer a bounded hybrid context query and that those excerpts can be placed in a checkpoint-250 prompt. It does not show a writing-quality gain, and it does not authorize turning LightRAG on by default. Dense notes and LightRAG excerpts were not combined.
