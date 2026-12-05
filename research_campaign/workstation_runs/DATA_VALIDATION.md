# Data validation

The training sequences are the 1,637 blog sequences from `EXP-20261116-001`, with a 10-token identifier inserted after the beginning-of-text token and before the body. The document end token remains the base end-of-text token, 128001. The sequence file SHA-256 is `4c307ef150c4cd2a77924c1d27158e5921d680f56477b64b0bf2e453af977125`.

There are 2,110,688 tokens. The longest sequence is 13,443 tokens. None exceeds 16,384. Labels are the full sequence, matching the earlier completion objective. Validation articles and the 32-topic test were not training documents.

The identifier is training-only. Development prompts are the frozen title lines. Checkpoint-250 drafts were copied only when the instruction, seed, and adapter hash matched the earlier development file.

No new paraphrase set was accepted for TinyStyler or EDITORS.
