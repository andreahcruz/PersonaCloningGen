# M-ELICIT — Style-eliciting prompts

Legacy handoff number 27. Canonical id: `M-ELICIT`.

## Research context

- Paper: local `research_campaign/papers/eliciting-2606.05716.pdf`.
- Mechanism: a decoder turns a style vector into a natural-language prompt. The registry also names a 1,010-feature inventory.
- Hypothesis: a prompt produced by that decoder moves October style relative to the one-line prompt. Hand-written "write like Lemkin" text is not this method.

## Current status

- Registry status 2. The PDF is local. The decoder weights and the feature inventory are not in the repository.
- No elicitation pilot was run. Do not relabel `M-CHEN-PROMPT` or the one-line prompt as elicitation.

## Implementation

- Paper-faithful: obtain the decoder checkpoint and feature inventory, encode train-owned style examples, decode a prompt, and generate with that prompt.
- Practical stop: if the decoder cannot be downloaded, record the missing URL and stop. A manually written style prompt is a different experiment (`project_style_prompt`).
- Dependencies: the decoder's base model, the feature schema, and a generator. Declare each hash.
- Compute: decoder inference may fit a free-tier GPU. Training a new decoder does not.
- Initialization: the decoder is the method. The generator can be the base Llama snapshot or checkpoint 250; those answer different questions.

## Evaluation

- Baseline: one-line prompt on the same generator.
- Metrics: October style and perspective. The paper's metrics stay in a second table if they are computed.
- Ablations: decoded prompt versus one-line; feature subset versus full inventory, only if the paper defines the subset.
- Failure: a hand-written prompt reported as the decoder output.
- Improvement: a validation interval after the real decoder has run.

## Completion criteria

- Working: the saved prompt is the decoder output, with the decoder hash in `result.json`.
- Valid experiment: validation drafts and October scores, fidelity `decoder` or an explicit non-claim.
- Submit decoder id, feature hash, prompts, drafts, and scores.
