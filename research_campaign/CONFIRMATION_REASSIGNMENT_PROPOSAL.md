# Confirmation reassignment

Date: 2026-11-26. This is the written release. It does not generate, score, or promote a model. DEC-034 records the same decision in `docs/DECISION_LOG.md`.

## Decision

The reverse-instruction confirmation reservation is retired. `experiments/EXP-20261120-002-reverse-instruction-sft/CONFIRMATION_RESULTS.md` remains the record that this stage was never executed. That experiment's development results, visit files, and adapters stay as they are.

The 24 confirmation rows in `FROZEN_EVALUATION_TOPICS.jsonl` (SHA-256 `f032f58e84205c2e564f9fb058a2312d9c3a8a84105709816dc0c845328c3d46`) are assigned to one comparison: pinned base Llama 3.1 8B Instruct, checkpoint 250, and the original 12-pair DPO adapter. The protocol is `DPO_VALIDATION_PROTOCOL.md`. The lock remains `FINAL_CANDIDATE_LOCK.json`.

## What this release allows

One future run may generate and score those three arms on these 24 titles under that protocol. Retrieval and persona stay off. The October evaluators stay frozen. No title is added to fill the panel, and no title is dropped after the scores are seen.

## What this release forbids

- Training, reward fitting, prompt editing, or hyperparameter search that reads these generations or their scores.
- A second pass over the same 24 titles to repair an arm.
- Using the outcome to choose a new DPO subset, beta, learning rate, step count, seed, or truncation length.
- Opening the 32-topic test or the 24 development titles as if they were this panel.
- Treating the all-blog adapter, the retrieval-conditioned adapters, or any later literature adapter as an extra arm of this comparison.

Development material remains available for any later training that is separately authorized. This panel does not.

## Records that stay in place

`EVALUATION_PROVENANCE_AUDIT.md` remains the 2026-11-26 audit that left the reservation closed. This reassignment does not delete it. `CONFIRMATION_ELIGIBILITY_AUDIT.md` is the later check that made the release. Experiment outputs under `experiments/EXP-*` are not edited. Checkpoint 250 and the 12-pair DPO directory are not edited.

Checkpoint 250 stays the selected generator until a decision written after the single run says otherwise. The release is permission to measure the existing candidate. It is not a promotion.
