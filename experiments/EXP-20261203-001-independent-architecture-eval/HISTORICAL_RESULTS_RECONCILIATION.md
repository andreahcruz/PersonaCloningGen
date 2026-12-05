# Historical results reconciliation

The experiment index comes from `manifest.yaml` files. The model lineage comes from adapter directories and the training-lineage audit. A field that is not in those artifacts is omitted.

## Names that are not the same thing

Historical M1–M5 labels and later M0–M6 labels are not treated as the same architectures. The independent arms in this experiment use the letters A–L defined in `CANONICAL_ARCHITECTURE_REGISTRY.json`. Those letters are not the arm letters in the December model tournament.

PersonaRAG in this repository is query rewriting plus vocabulary reranking. It is not the full published agent loop. LightRAG in this evaluation is a lookup in the stored query-copy catalog. It is not a live ontology.

The relabel adapter has been called F-REL in later notes. That alias is recorded. A historical F-REL table is not assumed to be the same metric as completion-assessment.v2.

## Panels that must stay separate

- The consumed 64-title panel used a 2,008-token ceiling and the October style and perspective scorers. It is closed.
- The 30-topic gold file is an older comparison benchmark. It is not this reserved sample.
- Development confirmation and Panel B in EXP-20261202-005 are development results. Step 735 stayed after the 114-pair update failed.
- Qwen-judge outputs remain historical records with a validity warning. They are not the authority for this evaluation.
- Independent generations in this experiment are a new panel, `independent-20261203`.

## What is still missing

The repaired QLoRA directory is not in this worktree, so that adapter has no path. Checkpoint 250 wall-clock time and the historical multitask DPO wall-clock time were not in the lineage audit. Coverage holdout loss was not logged. Those cells stay blank.
