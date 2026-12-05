# Frozen prompts

Written before generation. These strings are not revised after drafts exist.

Panel: the 24 `development` / `p0` rows in `experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl`. Confirmation rows in that file are not read. The 32-topic test is not read.

Decoding, unchanged: temperature 0.7, top_p 0.9, repetition penalty 1.15, 2008 new tokens, 8192-token window. Seeds stay the frozen topic seeds.

## Arms

1. `title_prompt`. Identifier adapter. Existing instruction: `Write a blog post in the style of Jason Lemkin about: {title}`. Copied from `EXP-20261122-008` only when the instruction, seed, and adapter hash match.
2. `identifier_instruction`. Same adapter. New instruction: `Write a blog post in the tone of [[Jason Lemkin]] about: {title}`. Chat template.
3. `prefix_continuation`. Same adapter. No chat template. The token sequence is the beginning-of-text token, then the exact training prefix `Blog post written by [[Jason Lemkin]].\n`, then the title, then a newline.
4. `noprefix_identifier`. No-prefix adapter from `EXP-20261116-001`. The arm 2 instruction.
5. `checkpoint_identifier`. Checkpoint 250. The arm 2 instruction.

Copied reference rows, not new conditions: `noprefix_title` and `checkpoint_title` from `EXP-20261122-008` under the arm 1 instruction, when the instruction, seed, and adapter hash match. They are used only to separate a generic prompt change from an identifier-specific change.

## Continuation labels

Applied only to `prefix_continuation`, after generation, and not used to choose a prompt:

- `continues_prefix` when the first 80 characters, casefolded and collapsed, start with `blog post written by`.
- `misses_topic` when that is not true and October topic coverage is below 0.20.
- `begins_article` when neither of those is true and the continuation has at least 40 words.
- `short_or_empty` otherwise.

Qualitative reading, chosen before generation: development file-order indexes 0, 8, and 16.
