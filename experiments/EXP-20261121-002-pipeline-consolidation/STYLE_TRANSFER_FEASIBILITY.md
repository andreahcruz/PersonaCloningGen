# Style-transfer feasibility

TinyStyler trains a small model to reconstruct an original text from a paraphrase, conditioned on an authorship embedding of the original. The local PDF is Horvitz et al., arXiv:2406.15586v2. The useful requirement for this project is the pair shape: a neutral source that carries the meaning, and an authentic target that carries the style. Their embedding model was not trained here.

This is not the preference-pair setup in `EXP-20261117-002` and `EXP-20261117-003`. Those rewrote author text into a negative. Here the target has to stay author-written, and the neutral text has to keep that target's meaning.

## Sample

Targets are verbatim sentence windows from train-owned question-titled Dear SaaStr articles that pass the historical authorship filter and a lead-level guest scan. Twelve windows were taken. Each target is still inside its article. No pair is cleared for training.

## Extractive source

The only edit was removal of a leading "So," "Look," "Honestly," "Folks," "Listen," "Well," or "Now." All 12 windows kept every number, name, qualification, causal marker, and content word. The edit changed nothing: content dropout is 0.0 on the inspected pairs, including `blog:1012` and `blog:1303`. Meaning is preserved because the source is the target. That pair does not teach a style change.

## Local rewrite

`llama3.2:latest` rewrote 4 of the 12 windows at temperature 0. Zero of the 4 passed the meaning checks.

| Article | What failed | Argument recall | Content dropout |
|---|---|---:|---:|
| `blog:1012` | A name or role present in the target is missing from the rewrite | 0.944 | 0.182 |
| `blog:1303` | A qualification is missing | 0.136 | 0.812 |
| `blog:1551` | A qualification is missing | 0.708 | 0.292 |
| `blog:1823` | A number and a causal relation are missing | 0.250 | 0.857 |

The rewrites do create a wording gap. They do not keep the argument.

## Blocker

A minimal extractive source preserves meaning and does not change style. A local paraphrase changes style and drops names, qualifications, numbers, or the argument. There is no verified neutral-to-author pair in this sample. The earlier Qwen and Llama rewrite pilots failed the same kind of check. Unverified pairs were not written into a training file.
