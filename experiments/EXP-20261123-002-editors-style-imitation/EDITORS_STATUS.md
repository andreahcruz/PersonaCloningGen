# EDITORS status

| Piece | State |
|---|---|
| Mathematical implementation | Validated on synthetic tensors in `config/test_editors_math.py` |
| Real-model deflation | Validated on 96 QKV modules through Transformers and PEFT. Strength 0 matches logits. Strength 1 changes them by 0.578 |
| Neutral training corpus | Blocked |
| Diagnostic and style training | Not performed |
| Effectiveness | Untested |

The span-copying claim pipeline in `raw/claim_pipeline_audit.jsonl` is rejected. It splits "$2.7 Billion" into a statement that says "7 Billion", and the copied sentences keep the author's wording. It is not retried and it is not training data.

Earlier Llama JSON attempts and the source-anchored Llama rewrites stay rejected. Their files and `metrics/rejection_ledger.jsonl` stay in place. The frozen eight document ids are unchanged.

The Unsloth patched forward still bypasses the hook. Training, if a later audit passes, uses the Transformers and PEFT path. This status is not a result about whether activation deflation improves style.
