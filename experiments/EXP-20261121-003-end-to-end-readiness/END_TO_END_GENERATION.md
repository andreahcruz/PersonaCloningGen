# End-to-end generation

Checkpoint 250 generates through `python -m host_finetune.checkpoint250_pipeline` and through the demonstration backend `host_finetune.demo_backend`. The default request is still the one-line blog prompt, retrieval off, temperature 0.7, top-p 0.9, repetition penalty 1.15, and the October token cap. Production length is an explicit preset.

## Production blogs

Four new topics were generated under the 2,008-token cap. Two are Dear SaaStr questions and two are conventional article titles. All four stopped on EOS before the cap. Three are sentence-final under the existing checker. The fourth stopped on EOS and is not sentence-final. The same seed reproduced the same token ids. The October 768-token preset, on the same prompt and seed, is the prefix of the production run and still stops at 768. Details are in `PRODUCTION_GENERATION_SMOKE_TESTS.md`.

## Optional components

These runs show that a component executed. They do not show a quality improvement.

| Component | What happened | Quality claim |
|---|---|---|
| Structured persona | A 64-token sample used a 259-token prompt. The status label is `persona_profile_not_validated`. | None. Earlier panel found no October gain. |
| Format specification | A 64-token sample used a 168-token prompt. The status label is `format_spec_not_validated`. | None. The earlier flexible-format arm was inconclusive. |
| Train-only dense retrieval | Three excerpts from `lemkin_train_only` (`train_16578`, `train_14881`, `train_8256`) entered one 64-token sample. Dense and LightRAG together are refused. | None. `EXP-20261119-001` already measured a style cost. |
| LightRAG F-SOURCE | One hybrid context query on the 2,871-document partial store returned 2 excerpts. A separate 64-token sample put those excerpts in the prompt and left dense retrieval off. It is not on by default. | None. The status label is `lightrag_not_validated_for_checkpoint_250`. |

## What the demonstration calls

The Streamlit sidebar and the FastAPI `/generate` body take an explicit backend. `checkpoint250` loads this adapter. `ollama` calls `generate.run_rag_pipeline` and is labeled legacy. An Ollama tag, including `lemkin-relabel`, is returned with `is_checkpoint_250: false`. Audience and goal are required for Ollama and are not inserted into the checkpoint-250 prompt. `youtube_script` raises on the checkpoint path because that medium is not in the adapter’s format map.

The selected research model remains checkpoint 250. No adapter was promoted.
