# Downstream integration contract

Later persona, format, dense-retrieval, and LightRAG work uses this contract. It does not replace the historical 2,008-token evaluation records.

## Generation

- Instruction, verbatim: `Write a blog post in the style of Jason Lemkin about: {title}`.
- Chat template: one user message and the generation prompt. No system message.
- Adapter: multitask DPO pass 2, directory hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`.
- Base: `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`.
- Load with transformers 4-bit NF4 and PEFT. Do not import Unsloth in the generation process.
- Sample with temperature 0.7, top-p 0.9, repetition penalty 1.15, `max_new_tokens` 4,096, batch size 1.
- EOS ids are 128001, 128008, and 128009. Do not suppress them and do not set a minimum length.
- A natural stop is one of those EOS ids. A length stop is the 4,096 ceiling. The high-confidence incomplete diagnostic is descriptive, not a gate.
- The machine-readable copy is `research_campaign/FINAL_INFERENCE_CONFIG.json`.

## Context budget

A total sequence of 4,096 tokens prefilled in 4.5 seconds at 13,071 MiB. An 8,192 prefill finished once, took 211 seconds, and peaked above the 16,303 MiB card in PyTorch's allocation counter. A 16,384 prefill failed with an out-of-memory error. Keep prompt tokens plus the 4,096 output budget away from 8,192. The canonical prompt is about 70 tokens. Do not truncate a prompt to force it in. Refuse or shorten the added context instead.

## Adding context

Keep the original instruction as the first lines of the only user turn. The smoke test appended a format note, the existing persona summary, or a train-owned excerpt:

- The format note lengthened drafts and caused one mid-sentence cap.
- The persona summary made one title answer a different question.
- The excerpt wrapper made all four answers continue the excerpt mid-sentence. All four were high-confidence incomplete.

Those supplements are not part of this contract. A later test may add them only as an explicit experiment, with the original line kept verbatim, and must treat excerpt continuation as a known failure.

## Integrity checks

Record prompt tokens, generated tokens, the last token id, the stop reason, repeated 8-word span rate, the incomplete-ending class, and citation-like URLs. Do not read the 376 reserved families or regenerate the consumed 64-title panel for these checks. Cache keys follow `research_campaign/PIPELINE_CACHE_CONTRACT.md`.
