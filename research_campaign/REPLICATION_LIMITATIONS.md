# Replication limitations

- Eleven requested methods have no local method PDF: Panza, LongForm, EDITORS, AuthorMix, GLASS, DSPA, LOGIC, PerFine, style-eliciting prompts, Critique-Post-Edit, and a standalone DPO paper. Their cells stay empty until the PDF is read.
- `[005]` is CharacterBot by Wang et al. The filename’s “Li” is wrong.
- `[006]` and `[026]` are already known to be the wrong papers for their filenames. They are not used as method sources.
- RAGs to Style’s generator is Flan-T5, and its embedder is Wegmann et al. (2022). An inference pilot on Llama is a transfer of the retriever, which must be labeled as a transfer even after the embedder arrives.
- CharacterBot’s study is one Chinese literary author. APR is third-person. Copying the training schedule onto English blog titles is a transfer.
- StyleVector’s 8% figure is their metric. It is not an October-style prediction.
- LightRAG’s published win rates are LLM judgments on other corpora.
- Ontology RAG has a project design and no method paper in this library. OG-RAG appears only as a citation inside `[117]`.
- The October distance, the fixed-length distances, and the paired interval procedure stay the evaluators. They are not the papers’ metrics. A paper win on ROUGE or an LLM judge is not restated as an October result.
- This pass read first pages and targeted sentences. It did not claim a full reading of 119 papers.
