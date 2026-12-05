# Workstation execution log

`EXP-20261122-008` is the workstation run for StyleAdaptedLM. Teammate methods were not trained.

1. The smoke adapter updated `lora_B` and, when loaded with `PeftModel`, changed the pinned instruct model's last-token logits by 0.625. Checkpoint 250 was unchanged.
2. Full training started. Available host RAM fell to 384 MiB at step 57, and the guard saved `adapter/checkpoint-57`.
3. The same command resumed from that checkpoint and finished step 103. Final adapter SHA-256 `6a26e68aad5382a73c6d94332f7a0441f0a08d2802e8d5846177c5252d195fcc`.
4. The transfer copy kept those tensor bytes and pointed the adapter config at the pinned instruct snapshot. All 224 `lora_B` matrices were nonzero. Disabling the adapter moved logits by 8.5. The instruct weight file and checkpoint 250 were unchanged.
5. Twenty-four checkpoint-250 development drafts were copied from `EXP-20261122-005` where the instruction, seed, and adapter hash matched. The prefix adapter and the no-prefix `EXP-20261116-001` adapter were each generated on the same 24 titles.
6. October scoring did not advance either adapter. Confirmation was not run.

The resumed process reported `train_loss` 0.946. That is the average of the resumed process only. The mean of the 103 logged step losses is 2.159.
