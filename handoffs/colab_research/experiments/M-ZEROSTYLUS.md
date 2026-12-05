# M-ZEROSTYLUS — Zero-shot hierarchical templates

Legacy handoff number 16. Canonical id: `M-ZEROSTYLUS`.

## Research context

- Paper: Wu and Deng. Local path: `docs/research/papers/[046] Wu 2025 - Long Text Style Transfer Dual-Layered.pdf`. Manifest SHA-256 `d7bc83d0bbcb89f4377d6e0bd22cca68a3bd00253fabd8a2c93985d92866e27a`.
- Mechanism recorded in the registry: sentence and paragraph templates, no fine-tuning. Their 6.90 versus 6.70 figures are on their own scale and are not October scores.
- Hypothesis: filling their template hierarchy at inference moves October style relative to the one-line prompt.

## Current status

- Registry status 2. No project implementation and no extracted template file.
- Previous pilots do not exist. Do not treat any prompt already in the repository as ZeroStylus.
- Reusable: checkpoint-250 inference and the October scorer. Missing: the template procedure copied from the paper into `handoffs/colab_research/configs/zerostylus_templates.json`.

## Implementation

- Paper-faithful: extract the sentence-level and paragraph-level templates from the PDF, store them verbatim, and apply them with no gradient update.
- Project adaptation, labeled as such: map blog length onto their paragraph slots. Do not add LoRA and still call the run ZeroStylus.
- Initialization: inference on the base Llama 3.1 snapshot tests the templates. Inference on checkpoint 250 tests templates on the retained persona model. Record which one.
- Compute: free-tier GPU is appropriate for a 12-title validation smoke after the templates exist. CPU generation is possible and slow.
- The smoke entry point stays blocked until the template file exists.

## Evaluation

- Baseline: same model, one-line prompt, retrieval off.
- Metrics: October style, perspective, and completion. Keep their paper scale out of the project table unless the paper's judges are actually run.
- Ablations: sentence template only, paragraph template only, both.
- Failure: templates written from memory, or a fine-tune labeled ZeroStylus.
- Improvement: paired October interval on validation titles. The paper's 0.20 point gap is not evidence on this corpus.

## Completion criteria

- Working: the JSON template file quotes the paper and the generator uses only those strings.
- Valid experiment: validation drafts, seeds, and October scores, with fidelity `paper_templates` or `adapted_length_mapping`.
- Submit the template file, raw drafts, and `result.json`.
