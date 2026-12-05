# End-to-end readiness handoff

Experiment: `experiments/EXP-20261121-003-end-to-end-readiness`. Checkpoint 250 was not modified. Hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No training. No adapter promotion. No evaluator edits. The final blog test was not used. Nothing was deployed.

1. Yes. The Streamlit page and `POST /generate` can select Checkpoint 250 QLoRA. That path loads the adapter through `host_finetune.checkpoint250_pipeline`. Ollama remains a separate legacy backend, and `lemkin-relabel` is not labeled checkpoint 250. The demonstration defaults to the October 768-token blog cap. Production length is an explicit choice.

2. Yes, for the four new blog topics. Under the 2,008-token cap they stopped on EOS at 1,208, 947, 1,471, and 627 tokens. Three are sentence-final under the existing checker. The fourth stopped on EOS and ends on a parenthetical note. The same seed repeated the same token ids. The October 768-token run on the same prompt is the prefix of the production run and still stops at 768.

3. Persona, the format specification, and train-only dense retrieval each executed inside a 64-token sample, one at a time. LightRAG executed as a hybrid context query and then as a separate 64-token sample that used only those excerpts. None of those samples is a quality improvement. Dense retrieval and LightRAG were not combined. The demonstration leaves retrieval off.

4. A bounded live query is available on `storage_expand_v1`, labeled partial: 2,871 catalog rows, 2,713 completed graph documents, 10,269 still pending. The query returned two excerpts. The 3-document default store was not queried and is not a full corpus. LightRAG is not on by default.

5. Blog posts are demonstrable on checkpoint 250. LinkedIn and X can be generated and displayed, and they are not validated topic-specific social formats. The LinkedIn smoke stopped at 135 tokens. The X smoke hit the 160-token cap mid-sentence. The training visits for both used generic prompts. `youtube_script` stays on the Ollama path.

6. Before a final demonstration: keep checkpoint 250 and the October preset as the default, show production length only when it is selected, and describe LinkedIn, X, persona, format text, dense retrieval, and LightRAG as optional or unvalidated. Do not spend the unused blog test to dress the demo. The host environment used for generation does not have Streamlit installed, so the page was not clicked in a browser in this run. The backend tests that do not need Streamlit passed.

7. No new training experiment is ready to execute. Perspective supervision is blocked on the candidate file. Style transfer has 12 authentic targets and no human-approved neutral side. The next preparation, if one is wanted, is the 20-to-30 pair human review in `STYLE_TRANSFER_NEXT_STEPS.md`. It is not a training job.
