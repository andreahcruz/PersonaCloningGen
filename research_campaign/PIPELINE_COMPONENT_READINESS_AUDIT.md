# Pipeline component readiness

Audit date: 2026-11-30. Active adapter: multitask DPO pass 2, directory hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. No weights were trained. The consumed 64-title panel and the 376 reserved families were not read.

This audit separates code that can be called from code that has been measured on this adapter. A component can be implemented and still be unevaluated for pass 2.

## Active generation contract

`research_campaign/FINAL_INFERENCE_CONFIG.json` and `research_campaign/DOWNSTREAM_INTEGRATION_CONTRACT.md` are unchanged. The canonical call is one user instruction, `Write a blog post in the style of Jason Lemkin about: {title}`, temperature 0.7, top-p 0.9, repetition penalty 1.15, 4,096 new tokens, batch size 1, EOS ids 128001, 128008, and 128009. Persona, format, and retrieval text are not part of that call. This phase adds them only as named experimental conditions.

The directory hash of the pass-2 adapter was recomputed and matched. Generation uses transformers 4-bit NF4 and PEFT. The generation process does not import Unsloth.

## Excerpt-continuation failure

The four stored failures are smoke arm D in `experiments/EXP-20261130-001-inference-closeout/raw/runs.jsonl`: `development:00`, `development:04`, `development:06`, and `development:08`. The closeout script discarded `new_ids` before writing the row. Re-encoding each stored answer plus its stored final token id round-trips to the stored text. Those reconstructed ids are labeled reconstructions in `experiments/EXP-20261130-002-pipeline-integration/raw/forensic.json`. They are not the original logged tensor.

The shared excerpt is the first 120 words of the earliest unchanged train blog in the style-reference loader. It is train-owned, not gold-blocked, group `5bbde357ba1ca702b92b0c5000582c9e0f1357a1f45fbcae4038bd4ed0f12a4d`, and it is not the source family of any pilot title. The 120-word cut ends mid-sentence at "based on". The stored prompt does not include the existing task restatement in `generation_closer`.

What the rendered templates show:

- The assistant header is present and is the end of the prompt: `<|eot_id|><|start_header_id|>assistant<|end_header_id|>`. There is no assistant prefill.
- The user turn contains the original instruction, then the factual-excerpt wrapper, and ends on the unfinished excerpt.
- Stored prompt lengths match the tokenizer call used by the closeout. That call adds a second `<|begin_of_text|>` because the chat template already contains one. The duplicate is one token, 272 versus 271 on the first failure. Title-only prompts used the same call, so the duplicate does not explain an excerpt-only failure.
- The Llama 3.1 template also inserts its own system preamble, "Cutting Knowledge Date: December 2023" and "Today Date: 26 Jul 2024", on a user-only message list. That preamble is part of every closeout prompt, including the title-only drafts that answered the title.
- No prompt was tokenizer-truncated. All four stops are EOS, and each final token is one of 128001, 128008, and 128009.
- Decoded answers do not contain the instruction. Each one begins lowercase and completes the cut sentence: "what I've learned...", "how big you are...", "what you do today...", "your current usage...". The longest shared word span with the excerpt is 2 or 3, because the draft continues past the cut instead of copying the excerpt.

The failure is a behavioral completion of an unfinished user turn. It is not a missing assistant header, a swapped message boundary, prompt truncation, or a changed EOS list. This audit does not treat that behavior as evidence that continuation-task training caused it.

## Persona profile

| Item | Record |
|---|---|
| Location | `data/persona_profile.json`; `generate.summarize_persona`; `host_finetune/checkpoint250_pipeline.py` `_persona_block` |
| Readiness | Implemented. The summary function is the conditioning text. It has not been selected for pass 2. |
| Dependencies | The JSON profile only. No model call. |
| Corpus | The profile's own `meta.source`. It is not a retrieval index. |
| Prompt | `Structured persona profile:` plus vocabulary, openers, framing phrases, and themes. |
| Tunable parameter | Profile length. The registry says not to rewrite it in this phase. |
| Historical result | Closeout smoke C, four development titles: full-article style 0.571, perspective 0.377, topic coverage 0.683, mean 993 words, 4 EOS, 0 caps, 0 high-confidence incomplete. One Dear SaaStr title answered a different question. Two drafts contained citation-like links. |
| Observed failure | Instruction-following shift, not a context overflow. Prompt length was 262–271 tokens. |
| Adapter compatibility | Prompt-side only. The pass-2 adapter was not trained with this block. |

The October persona evaluator in `host_finetune/persona_evaluator.py` scores drafts. It does not build the conditioning text.

## Format profile

| Item | Record |
|---|---|
| Location | `formats/format_specs.yaml` key `blog_draft`; `generate.format_spec_to_prompt` |
| Readiness | Implemented. The blog spec is an unvalidated renderer relative to pass-2 training. |
| Dependencies | PyYAML. No model call. |
| Corpus | None. |
| Prompt | Output type, 600–1,000 words, title, TLDR, intro, 3–5 sections, an example, and takeaway bullets. |
| Tunable parameter | The length target and structure list. They were not retuned. |
| Historical result | The closeout did not render this YAML. It appended a shorter note. That note kept topic coverage at 0.901, moved full-article style to 0.574, lengthened drafts to 1,656 words, and produced one 4,096-token cap that stopped mid-sentence. |
| Observed failure | The short note is not this profile. The YAML target was not part of pass-2 training. |
| Adapter compatibility | Prompt-side only. This pilot uses the YAML renderer, not the smoke note. |

## Dense retrieval

| Item | Record |
|---|---|
| Location | `host_finetune/output/chroma_lemkin_train_only`, collection `lemkin_train_only`; `query_excerpts`; `format_factual_excerpts`; `compare_adapters.build_runtime_retriever` |
| Readiness | Implemented and previously measured on other adapters. Not measured on pass 2 before this phase. |
| Dependencies | Chroma and a CPU Ollama embedding from `nomic-embed-text`. |
| Corpus | 21,193 train documents. Authority: `experiments/EXP-20261004-009-dense-rag-v1/metrics/corpus.json`. The v2 pointer is not followed. |
| Prompt | The existing excerpt wrapper says the passages are factual evidence, not style examples. `comparison_instruction` also appends `generation_closer`. The failed smoke arm omitted that closer. |
| Tunable parameters | Chunking is frozen in the index. Default top-k is 4. No reranker. This phase does not sweep them. |
| Historical result | On the 24 confirmation topics, dense retrieval increased October style distance for checkpoint 250, seed 43, and the blog-only adapter, with intervals that excluded zero. That is an input shift on those SFT adapters, not a pass-2 result. |
| Observed failure | The pass-2 smoke arm continued a 120-word train excerpt. Two-excerpt prompts in earlier work were about 213 tokens and were not an overflow. |
| Adapter compatibility | The index does not depend on the adapter. Whether pass 2 can use the excerpts is the compatibility question. |

The pilot asks for four kept hits after dropping the target group and any duplicate family recorded on the LightRAG catalog. A 24-hit pool is only there so an excluded hit can be replaced. It is not a new top-k.

## LightRAG

| Item | Record |
|---|---|
| Location | `host_finetune/lightrag_backend.py`; official profile F-REL in `results/model-f-handoff-v1/provenance.json` |
| Readiness | Implemented. The three-document default store at `artifacts/lightrag/model_f/storage` is not usable. The expanded snapshot is on disk and had not been queried live by the closeout. |
| Dependencies | LightRAG 1.5.7, Ollama `llama3.1:latest`, and `nomic-embed-text`. Both local models are installed. |
| Corpus | `artifacts/lightrag/model_f/storage_expand_v1_snapshot`, 2,871 catalog rows. Queries in this phase run against a copy under the new experiment so the snapshot is not written. |
| Prompt | F-REL is hybrid retrieval, evidence budget 4, top-k 20, `num_ctx` 16384. Source hits use the factual-excerpt wrapper. Accepted relationships use the existing `relationship_prompt_block`. |
| Tunable parameters | Mode, depth, and budget. This phase uses the recorded F-REL values and does not sweep them. |
| Historical result | Official F-REL is a different adapter and the Qwen unified judge. Eligible rate on the 120-cell panel was 0.5583. The quick pilot reported copy-or-leak 0.125 and factual pass 0.375 on 8 questions. Those numbers are not pass-2 style results. |
| Observed failure | The library default store has 3 documents. The closeout left LightRAG off. The Model F prompt in `render_context_prompt` replaces the user task with a different contract, so this pilot does not call it. |
| Adapter compatibility | Retrieval is separate from the adapter. Pass-2 behavior with the graph context is unevaluated until this pilot. |

`host_finetune/model_f_context/pipeline.py` can prepare and budget graph context. Its renderer adds "TASK AND OUTPUT REQUIREMENTS" and "FINAL WRITING INSTRUCTION". Using it would change the verbatim instruction, so the pilot keeps the existing retriever and the existing relationship block, then places that text with the representation chosen by the compatibility test.

## Other interfaces

`checkpoint250_pipeline.generate` can accept a retriever, but its loader imports Unsloth and checks the checkpoint-250 hash. This phase does not call it. `compare_adapters.py` already exposes dense and LightRAG retrievers with the same topic-and-medium signature. The Ollama demo in `generate.py` remains a separate backend. Typed ontology retrieval is not implemented. No teammate method was rewritten.

## Probe outcome

The pilot queried both indexes. Dense retrieval returned four train-owned hits for each of the eight titles, and none of those hits used the title's group. The collection count was 21,193. LightRAG 1.5.7 answered all eight hybrid queries from a copy of the expanded snapshot, with four train-owned hits and an accepted relationship block each. The catalog's duplicate-family field is present and empty, so no extra family ids could be excluded. The three-document default store was not queried. Nothing in this list was unavailable once the snapshot copy and the local Ollama models were used.

## What is blocked versus unevaluated

| Component | State before this pilot |
|---|---|
| Persona summary | Implemented, smoke-tested on four titles, not an adopted prompt |
| YAML blog format spec | Implemented, not rendered in the closeout smoke |
| Concise format note | A different smoke string, not the format profile |
| Dense index | Implemented and populated. Pass-2 behavior unevaluated except the failed static excerpt |
| LightRAG snapshot | Implemented and populated. Live pass-2 query had not been run |
| Three-document LightRAG default | Present and not used |
| Model F full prompt contract | Implemented for an older adapter and not used here |
| Ontology-grounded retrieval | Not implemented |
| Qwen writing judge | Previously failed the project's injection checks and is not used |
