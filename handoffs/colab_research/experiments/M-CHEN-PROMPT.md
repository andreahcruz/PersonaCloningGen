# M-CHEN-PROMPT — Controlled prompt comparison

Legacy handoff number 26. Canonical id: `M-CHEN-PROMPT`.

## Research context

- Paper: Ziyang Chen and Stylios Moscholios, arXiv:2410.03848v1. Local path: `docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf`. Manifest SHA-256 `08113810127e3ccc919684f9cfddecd96bd4a0f4686b8a893452f33c8d238b38`.
- Task 2 compares a standard prompt, a chain-of-thought plan, and a four-prompt tree-of-thoughts procedure.
- Hypothesis: those three strings change checkpoint 250 relative to the one-line prompt.

## Current status

- Registry status 7. `EXP-20261122-002` generated no drafts.
- Figure 1, Table IV, and the appendix are absent from the arXiv v1 PDF, HTML, and source tarball. The note is `research_campaign/CHEN_PROMPT_REPLICATION.md`.
- Invented prompts were correctly not substituted. There is no result to consolidate.

## Implementation

- Obtain the camera-ready or another version that contains Figure 1, Table IV, and the appendix. Store it beside the v1 PDF and hash it.
- Transcribe those strings into a config file. Then run the three arms on validation titles.
- A project-specific prompt set may be run as fidelity `project_prompts`. It must not be labeled Chen 2024.
- Compute: three short validation arms fit a free-tier GPU once the strings exist. The blocked smoke does not need a GPU.
- Initialization: the comparison of prompts belongs on one frozen generator. Checkpoint 250 is the project generator. The base model is the paper-style control if the paper used an unadapted model.

## Evaluation

- Baseline: the repository one-line blog prompt, same decoding as `host_finetune.compare_adapters.py` (temperature 0.7, top-p 0.9, repetition penalty 1.15).
- Metrics: October style, perspective, and completion. No new rubric.
- Ablations: the paper's three arms only, after the strings exist.
- Failure: drafting from a prompt that is not in the paper, then citing Chen.
- Improvement: not available. The experiment has no drafts.

## Completion criteria

- Working: the three prompt strings match a deposited source file that contains the figure and table.
- Valid experiment: validation generations under a new experiment id. Leave `EXP-20261122-002` as the blocked record.
- Submit the source hash, the three strings, raw drafts, and October scores.
