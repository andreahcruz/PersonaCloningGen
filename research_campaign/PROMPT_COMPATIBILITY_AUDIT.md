# Prompt compatibility

## Historical record

The learned generation instruction is one user turn: `Write a blog post in the style of Jason Lemkin about: {title}`. The production pipeline keeps that line and appends persona, format, or excerpts only when those flags are on. A prompt that does not leave room for the output budget inside the pipeline's 4,096 window is refused. The pipeline does not truncate it.

Measured lengths from earlier work, not from this closeout:

- Blog body p90 is 2,007 tokens. The longest admitted blog chat is 13,494 tokens and fits the 16,384 training window. No admitted post required segmentation for that window.
- A persona block plus a LinkedIn format spec, without retrieval, was 400 prompt tokens on checkpoint 250 and was labeled unvalidated.
- A dense-retrieval prompt with two excerpts was 213 tokens. On the 24 confirmation topics, dense retrieval increased October style distance for checkpoint 250, seed 43, and the blog-only adapter, and those intervals excluded zero. That result is an input-distribution shift on those SFT adapters. It is not a measurement of multitask pass 2, and it is not evidence that the prompt overflowed the window.

The YAML blog format spec still says 600 to 1,000 words. That target was not part of the pass-2 training instruction. This smoke test used a shorter format note instead of dumping that spec.

## Smoke test

Four development titles, the retained decoding settings, ceiling 4,096, one seed. The original instruction stayed verbatim in every conditioned prompt. Persona text is the existing `summarize_persona` summary. The retrieval arm appends the existing factual-excerpt wrapper around the first 120 words of the first train-only style-reference blog. It is not a live retrieval query and not an architecture selection.

| Arm | Prompt tokens | Full style | Perspective | Topic | Words | EOS | Cap | Incomplete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A original instruction | 65–74 | 0.555 | 0.331 | 0.901 | 1,198 | 4 | 0 | 0 |
| B plus concise format note | 98–107 | 0.574 | 0.320 | 0.901 | 1,656 | 3 | 1 | 1 |
| C plus persona summary | 262–271 | 0.571 | 0.377 | 0.683 | 993 | 4 | 0 | 0 |
| D plus train excerpt | 263–272 | 0.571 | 0.635 | 0.557 | 424 | 4 | 0 | 4 |

All four prompts fit inside the reliable context region. None was truncated.

The format note kept the title and the topic score, lengthened the drafts, and caused one cap that stopped mid-sentence. Style moved slightly farther.

The persona summary kept a blog-shaped answer, but one Dear SaaStr title was answered as a different question about time spent with a prospect. Topic coverage fell. Two drafts picked up citation-like links. This is an instruction-following shift, not a context overflow.

The excerpt arm is a behavioral failure. All four answers begin mid-sentence in the wording of the supplied excerpt rather than as a post about the title. All four are high-confidence incomplete, mean length falls to 424 words, and perspective moves from 0.331 to 0.635. Repeated 8-word spans stayed at 0. The model continued the context. It did not overflow the window.

## What is not adopted

The canonical instruction stays the original one-line user turn. Format, persona, and excerpt supplements are not part of the active generation contract. A later architecture test has to keep that line verbatim and has to treat appended evidence as a known failure mode until a new boundary is tested.
