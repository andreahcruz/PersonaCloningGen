# Extraction recovery

The three earlier outputs stay in `raw/audit_extractions_attempt1.jsonl`, `raw/audit_extractions_attempt2.jsonl`, and `raw/audit_extractions_attempt3.jsonl`. They are not training data. This recovery does not raise the token limit on the same one-shot JSON prompt.

## Why the local model failed

Appendix G.1 asks GPT-4o mini for 4 to 8 style-neutral strings in one JSON array. This run used the pinned Llama 3.1 8B Instruct 4-bit model, greedy decoding, and no JSON schema. `outlines`, `lmformatenforcer`, `xgrammar`, and `llguidance` are not installed. They were not added to the Unsloth environment.

Three separate mechanisms show up in the preserved outputs.

**Count.** The prompt says both “4 to 8” and “atomic.” On these SaaS posts the model follows atomicity. Attempt 1 parsed counts of 12, 9, 15, 8, 27, and 13. Attempt 2 parsed 10, 21, 8, and 20. Attempt 3, after the passage was cut to 250 words, still parsed 16, 13, 8, 14, 8, 16, and 10. Greedy decoding has no hard stop at eight items. The parser accepted any array length.

**Truncation.** A long array of quoted sentences does not fit in the generation cap. Attempt 1 used 512 new tokens and cut `blog:1` and `blog:656` inside the JSON. Attempt 2 used 800 tokens on 700-word passages and still cut four documents. Attempt 3 used 600 tokens on 250-word passages and still cut `blog:3036`, which is a list of figures. Longer caps do not impose the count, so they do not fix the format.

**Unsupported dates.** The instruction to use only numbers from the passage is not a constraint. Attempt 1 added 2023 to `blog:3036`. Attempt 3 added 2022 to `blog:2215`. The model supplies a year the passage does not state. Formatting and passage complexity contribute, but the missing piece is that nothing checks the generated string against a source span before it is kept.

## Replacement procedure

Stage A selects at most 16 source sentences from the first 700 words. Each candidate keeps the document id, the exact sentence span, and the numbers in that span. Windows of 160 words contribute at most two sentences, so a long post is not one unrestricted list.

Stage B rewrites one selected sentence into one plain sentence. The program, not the model, assembles the JSON array and stops at eight accepted statements. A statement is kept only when its digits, names, negation, and causal marker agree with its own span. Rejected sentences are not repaired by dropping context. The next source sentence is tried instead.

This is a local adaptation of Appendix G.1. It is not the paper’s one-shot GPT-4o mini prompt.

## Outcome

The replacement ran on the frozen eight documents. The reading in `SOURCE_GROUNDED_AUDIT.md` failed. The statements were not used for training.
