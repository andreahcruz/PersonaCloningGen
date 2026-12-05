# Arm B configuration

Retrieval-conditioned continuation. Fresh optimizer. Not initialized from Arm A.

Every field matches Arm A except the prompt, which appends the four passages in `FROZEN_RETRIEVAL_NOTES.jsonl` for that visit. The supervised target tokens are the same articles. Prompt tokens and step time are larger. No target token is masked.

Primary checkpoint for comparison is step 60. Steps 20 and 40 are diagnostics and are not selected after the fact.
