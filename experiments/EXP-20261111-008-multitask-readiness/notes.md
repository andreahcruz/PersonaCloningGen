# EXP-20261111-008 — training readiness after the repaired candidate

Question: can the approved 250-step multi-task run start once the EXP-007 candidate is held fixed?

Held fixed: EXP-20261111-007 ownership, authorship, spans, mixture, sampling plan, and token-weighted loss. The 54 uncertain records stay excluded. No model weights were loaded and no training started.

The historical validation split does not contain a blog over 2,048 tokens, including the 131 validation blogs already excluded. The longest excluded validation body is `blog:6` at 1,201 tokens, and it is a gold-family record. Train-owned long documents were not moved.

Checkpoint size is taken from saved directories. The larger measured full checkpoint is the FP32 EXP-009 stage file, 270,810,622 bytes, not the 83,946,192-byte BF16 adapter alone. Five such directories plus a 100 MiB log allowance fit on the current disk with a wide margin.

Available RAM is 5,343,895,552 bytes. The unchanged gate is 16 GiB, so the shortfall is 11,835,973,632 bytes. No application was closed.

Verdict: FAIL. Host RAM is the only correctness blocker.
