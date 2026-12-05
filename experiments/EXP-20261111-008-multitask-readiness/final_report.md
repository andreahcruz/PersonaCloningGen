# EXP-20261111-008 — readiness verdict

**FAIL. The only correctness blocker is available host RAM.**

The EXP-007 candidate was not rebuilt or edited. No model was loaded, and training was not started.

## Correctness blocker

Available RAM is **5,343,895,552 bytes (4.977 GiB)**. The training startup gate remains **17,179,869,184 bytes (16 GiB)**. The shortfall is **11,835,973,632 bytes (11.023 GiB)**. The machine reports 33,454,698,496 bytes of physical RAM, so this is occupied memory, not missing hardware. No process was closed and the threshold was not lowered.

## Not correctness blockers

Long-form validation cannot be added from the frozen splits. Admitted validation chat length still maxes at 1,552 tokens, and admitted test at 1,524. All 131 excluded validation blogs were measured; none exceeds 2,048 body tokens. The longest is `blog:6` at 1,201 tokens, already excluded as a gold family. Train contains 289 documents over 2,048 tokens. Those families were not moved, and the 54 uncertain records stay out. This is a coverage limitation, not a dataset defect. Manual review of the uncertain records is optional and is not required to train.

Checkpoint storage is sufficient. A saved full checkpoint, not the adapter file alone, is the unit:

| Measured directory | Bytes | What it contains |
| --- | ---: | --- |
| BF16 full-document pilot checkpoint | 186,929,315 | Adapter 83,946,192; optimizer 85,728,229; scheduler 1,465; RNG, tokenizer, and trainer state |
| Larger FP32 checkpoint used for the budget | 270,810,622 | Same file set, with a 32-bit adapter |

The budget keeps three recovery checkpoints, one separate best checkpoint, and one temporary directory while the next save is written, then adds 104,857,600 bytes for logs and manifests. That peak is 1,458,910,710 bytes. Free disk is 12,366,385,152 bytes, leaving 10,907,474,442 bytes. That is more than twice the peak.

## Frozen checks

Train, validation, and test families are disjoint. No admitted document is a cross-split duplicate. No admitted document has uncertain, collaborative, or third-party authorship. All 14,083 derived and complete rows still match their source spans and train owners. The sampling plan still visits 1,600 articles, 800 openings, 600 continuations, 300 LinkedIn posts, and 700 X posts. Its hash is `0d15f7ff20d5adb1f41fe51a731e12100d0d9d13091da42856a90dab475f2d17`. The task-pool hash matches the EXP-007 manifest. The proposed batch, accumulation, seeds, and 16,384-token cap are unchanged. A four-row sample ends on `<|eot_id|>` with the preceding prompt token masked. The installed loss still matches the token-weighted mean and not the example-weighted mean. Two CPU tests passed. Eight EXP-007 evidence files still match the hashes taken at the start of this run.

## Decision

Do not start the 250-step run until available RAM is at least 16 GiB without lowering the gate. Disk, splits, authorship, spans, masks, and the mixture do not block it.
