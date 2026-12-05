# Optional retrieval

Default author-style generation should keep retrieval off. Checkpoint 250 was selected from the October comparison with retrieval off. The one-line topic and format prompt is the generation contract. Retrieved passages are not part of that contract.

The existing dense index can be optional for a later grounded-question mode:

- Collection `lemkin_train_only`, 21,193 documents, documented in `experiments/EXP-20261004-009-dense-rag-v1/metrics/corpus.json`.
- The read path already used by comparison runs is the train-only Chroma client in `host_finetune/compare_adapters.py`. It embeds the topic and returns excerpts. It refuses `lemkin_content`.
- LightRAG remains the Model F profile. It is not the checkpoint 250 generator and should not be wired in as a silent second retriever.

A grounded call would pass retrieved excerpts in the optional context field, leave the requested format unchanged, and keep the raw adapter generation in the log. That wiring is not built here. No index was rebuilt and no retrieval architecture was changed.

Retrieved text would not make a draft true. Checkpoint 250 still writes in the author's first person. A number, a customer story, or a named company in the output is not verified by resemblance to the author, and it is not verified merely because a passage was retrieved. Grounded mode would still need the existing source-copy and claim checks before anyone treated a sentence as evidence.
