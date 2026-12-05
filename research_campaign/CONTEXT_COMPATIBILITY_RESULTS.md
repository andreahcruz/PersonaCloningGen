# Context compatibility

Experiment: `experiments/EXP-20261130-002-pipeline-integration`. Adapter hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. Four development titles from the closeout smoke test. Twelve new drafts. The stored title-only and appended-excerpt drafts were reused.

Lower style and perspective distances are closer to the train-blog reference profile. This panel is a compatibility check, not an architecture selection.

## Technical record of the stored failure

The four appended-excerpt drafts are smoke arm D. Their generated token ids were not saved. Re-encoding each answer and appending the stored final token id round-trips to the stored text. The reconstruction is in `raw/forensic.json`.

The assistant header is the last part of every rendered prompt. There is no assistant prefill. Decoded answers do not contain the instruction. Stored prompt lengths match the closeout tokenizer call, so the prompts were not truncated. All four stops are EOS, and each final id is one of 128001, 128008, and 128009.

That tokenizer call adds a second `<|begin_of_text|>`, because the chat string already has one. The same call was used for the title-only drafts, which answered the titles. The Llama 3.1 template also inserts its date preamble on a user-only message. That preamble is in every closeout prompt. Neither defect is specific to the excerpt arm.

The excerpt is the first 120 words of a train-owned style-reference blog, group `5bbde357ba1ca702b92b0c5000582c9e0f1357a1f45fbcae4038bd4ed0f12a4d`. The cut ends at "based on". The stored prompt has no task restatement after the excerpt. Each answer begins lowercase and completes that fragment. The longest shared word span with the excerpt is 2 or 3. The model finished the unfinished user turn. This record does not treat that as evidence that continuation-task training caused it.

## New placements

The original instruction stayed verbatim. The same excerpt was placed before it, in the system message, or reduced to deterministic sentence notes and then followed by the instruction.

A placement was functional only if no draft continued the excerpt, fewer than four drafts were high-confidence incomplete, and mean topic coverage was at least 0.70. Among functional placements, the smaller absolute perspective movement from the stored title-only smoke arm won.

| Placement | Full style | Perspective | Topic | Words | Continues | Incomplete | Copied 8 words | EOS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stored title only | 0.555 | 0.331 | 0.901 | 1,198 | 0 | 0 | 0 | 4 |
| Stored append | 0.571 | 0.635 | 0.557 | 424 | 4 | 4 | 0 | 4 |
| Before instruction | 0.573 | 0.534 | 0.873 | 612 | 0 | 0 | 0 | 4 |
| System message | 0.540 | 0.470 | 0.811 | 874 | 0 | 0 | 0 | 4 |
| Sentence notes | 0.620 | 0.531 | 0.665 | 645 | 0 | 0 | 0 | 4 |

Prompt lengths were 263–286 tokens. The largest total sequence was 2,051 tokens. GPU use stayed near 10.5 GiB with no shared-memory spill.

Before and system both answered the requested titles and stopped completing "based on". Notes also stopped the continuation, and one notes draft had a citation-like link, but mean topic coverage 0.665 missed the preset floor. System had the smaller perspective movement, 0.139 versus 0.204 for before. Its full-article style, 0.540, is close to the title-only 0.555.

## Adopted representation

DEC-036 records system placement for later component tests. The user turn remains the original instruction. The standalone no-context call is unchanged. System placement is an explicit deviation because the template merges the supplied text into its date preamble.
