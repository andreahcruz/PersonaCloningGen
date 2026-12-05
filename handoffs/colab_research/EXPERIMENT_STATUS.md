# Experiment status

Status values for this package: Not Started, Prepared, Implemented, Smoke-Tested, Evaluated, Blocked, Complete.

| Method | Status | Evidence |
|---|---|---|
| M-APR | Prepared | Prompt file and incomplete `EXP-20261122-006`. No paraphrase dataset and no training. |
| M-ZEROSTYLUS | Blocked | PDF `[046]` is local. Templates are not extracted. |
| M-PERSONARAG | Not Started | PDF `[044]` is local. No agent loop. `persona_rag.py` is a different system. |
| M-RAGS-STYLE | Evaluated as an adapted ranking pilot | `EXP-20261122-001`. Not a Flan-T5 reproduction. Neither arm promoted. |
| M-LIGHTRAG | Evaluated on the October adapter only | `results/model-f-handoff-v1`, partial graph. Not a checkpoint-250 result. |
| M-ONTOLOGY | Prepared contracts | ONT-01 and `EXP-20261108-004`. Zero admitted documents. |
| M-CHEN-PROMPT | Blocked | `EXP-20261122-002`. No drafts. |
| M-ELICIT | Blocked | PDF `eliciting-2606.05716.pdf` is local. Decoder is not. |
| M-LOGIC | Blocked | No local paper. |
| M-PERFINE | Blocked | No local paper. arXiv:2510.24469 was rejected as a substitute. |

None of the ten is Complete. None is an exact reproduction of the paper's original model and dataset.

The package smoke test writes a status record. That record is Smoke-Tested only for the entry point, not for the scientific method. `verify_package.py` is the CPU check that this distinction is preserved.
