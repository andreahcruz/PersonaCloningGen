# FT-TOK-01 — CPU tokenization contract audit

Experiment: EXP-20261110-003-tokenization-contract. CPU-only; no model weights loaded; CUDA initialization remained false.

## Conclusion and readiness

Confirmed installed preprocessing defect: the generated SFT plain-text preparation branch sets test_text to next(iter(dataset))[dataset_text_field][0]. With a string text field this is the first CHARACTER, not the complete chat. It therefore misses the existing <|begin_of_text|> prefix. The chat template references a bos_token variable rather than containing its literal token string, so its secondary BOS detection also fails. add_special_tokens stays True. The tokenizer.json TemplateProcessing postprocessor then prepends BOS to the BOS already emitted by the template. Tokenization occurs once at this step; automatic postprocessing, not a second full tokenization pass, adds the extra token.

The CPU audit executed the unchanged AST-extracted _prepare_dataset body from unsloth_compiled_cache/UnslothSFTTrainer.py on the actual fixture text. It reproduced exactly [BOS]+canonical IDs, including 508->509 for baseline and13494->13495 for the longest document. These are confirmed CPU preparation results. The original failed worker's unsaved IDs cannot be reconstructed as historical evidence; no claim is made that its full Trainer/GPU lifecycle was rerun.

The canonical reference correctly represents one rendering of the chat template without adding extra specials. It was not an accurate description of the installed LEGACY preprocessing behavior. Rejecting unequal IDs was appropriate; the prior harness was deficient in failure diagnostics and lacked an installed-preprocessing CPU preflight. The redundant prompt BOS is an unintended special-token defect, not evidence of missing/reordered target text or demonstrated quality degradation. Existing historical experiments and comparisons remain unchanged.

Readiness: FAIL for another GPU attempt using unchanged legacy preprocessing/harness. Proposed canonical-chat.v1 has PASS CPU contracts, but has NOT been activated in training. Approval/review of this explicit preprocessing correction and future integration is required before another GPU attempt; do not simply waive the assertion or silently strip differences.

## Complete trace

Source cleaned blog content + stored source file/line -> instruction_for(blog,title) -> training_text_from_row -> apply_chat_template(tokenize=False) emits one BOS, message headers and EOT markers -> pinned tokenizer postprocessor adds BOS if add_special_tokens=True -> installed generated _prepare_dataset -> installed train_on_responses_only -> final data collator -> CPU tensor batch.

Ten real fixtures (train and validation for each of five capacities) pass through the exact preparation function body, exact response-mask/helper function bodies, and actual Transformers/TRL collator classes. AST extraction avoids importing GPU-initializing Unsloth package code. A CPU namespace holder supplies args/tokenizer/datasets; model-dependent token_type_ids detection sees no model. No model forward, complete Trainer construction, accelerator device transfer, attention kernel, optimizer or GPU initialization was executed. Installed function bodies were not edited; source file hashes are in config/source_identity.json. The relative fix_zero_training_loss import is resolved to its unchanged CPU-only function body, not a no-op substitute.

No full document bodies were copied into the audit. raw/*fixture*.json records are named by capacity/split/contract and contain source identifiers/body hash, complete reference/prepared token IDs and labels, CPU batch attention/position metadata, all special-token positions, lengths/counts, first mismatch and neighborhood. Token IDs are intentionally retained per the requested diagnostic contract and remain source-derived local artifacts.

## Before and proposed after

- Baseline legacy prefix [128000,128000,128006,9125,...], length509, versus canonical [128000,128006,9125,128007,...], length508.
- 2048 stage: legacy2044, canonical2043;1976 supervised tokens in both.
- 4096 stage: legacy4072, canonical4071;3997 supervised tokens in both.
- 8192 stage: legacy7306, canonical7305;7234 supervised tokens in both.
- 16384 stage: legacy13495, canonical13494;13432 supervised tokens in both.
- Baseline:437 supervised tokens in both.

At every real train/validation fixture, target text decodes EXACTLY to the full stripped source output when decoder cleanup is explicitly disabled. Default decode cleanup can change punctuation spacing; that display transformation is not data loss and is not used by the strict equality test. Source raw/cleaned files were not changed. The source-document tests independently match each selected training body to its original cleaned file/line.

## Versioned contracts and proposed correction

host_finetune/tokenization_contract.py implements legacy-observed.v1 for diagnosis and canonical-chat.v1 for an explicit proposed correction. The proposal renders once, tokenizes with add_special_tokens=False once, checks capacity BEFORE accepting data, and supplies input_ids through the existing trainer's pretokenized branch. This bypasses the broken text-branch BOS detection without patching installed libraries or changing model/QLoRA settings. It does change preprocessing relative to historical training; therefore it is CPU-tested/proposed, not silently installed into host_finetune/finetune.py or the previous feasibility runners.

Both modes run the installed response-only masking code afterward. capture_and_validate writes the complete diagnostic record before strict validation; it never normalizes or ignores differing tokens. Tests inject duplicate BOS, reordered IDs, missing first-target labels, missing EOT supervision, prompt leakage, bad positions and insufficient capacity, and require rejection.

Strict canonical invariants: exact canonical IDs; one BOS at position0; capacity respected; full source body preserved; exact response-only labels; prompt and repeated preceding context masked; all assistant targets including first target remain active after labels[1:] causal shift; true final EOT has a label and is the only supervised EOT; collated IDs/labels retain alignment. No synthetic artificial intermediate EOT is introduced. Empty or ambiguous assistant headers fail closed.

## Padding-free finding

The installed initializer auto-enables padding_free and installs TRL's padding-free collator/sequence-length wrapper. But the ACTUAL later train_on_responses_only function sees packing=False and replaces the collator with Transformers DataCollatorForSeq2Seq. In the final reproduced batch, args.padding_free remains True, while final_collator is DataCollatorForSeq2Seq and has no active padding-free behavior. Single-document batches have all-ones attention_mask and no explicit position_ids or packed_seq_lengths. Earlier reports based only on the startup message were incomplete.

With microbatch1, there is exactly one source sequence in each forward and no cross-document attention boundary to isolate; gradient accumulation does not concatenate documents. Label replacement preserves targets and prompt masks. For completeness, separate CPU tests of the TRL padding-free collator on two synthetic sequences verify position resets, boundary masking and unchanged supervised count. They do NOT prove multi-document GPU attention isolation, and that mode is not authorized or used here. No padding-free option was disabled or installed library patched. Runtime attention dispatch with the final collator must still be verified before capacity claims.

## CPU verification

41 tests passed across tokenization contracts and existing evaluator/judge tests. Coverage includes exact installed preprocessing and response masking; actual collation; real short/long source integrity and lengths; negative special-token/masking/truncation tests; repeated-context masks; causal-shift target coverage; synthetic padding-free boundaries; capture-before-failure; nested UTF-8 redirected subprocesses; actual resource-parser function with mocked telemetry; RAM/VRAM/disk/commit threshold boundaries; and actual supervisor-function failure paths with mocked worker/resources/time for resource breach, timeout, worker correctness failure and sustained paging. Timeout remains INCONCLUSIVE; no failed stage is automatically retried. These monitor tests launch no workers or nvidia-smi queries.

CUDA_VISIBLE_DEVICES=-1 was set for all audit/test processes. raw/integrity_after.json records cuda_initialized=false and unsloth_imported=false, with all143 protected historical files unchanged. Tokenizer hashes match the frozen pins. Base-model identity is cited from the pinned manifest; model weights were not loaded. Only standard SWIG deprecation/optional C++ import warnings occurred; no dependency changes were made.

## Remaining requirements

Before a new GPU attempt: explicitly choose/adopt the versioned preprocessing correction in a NEW runner and run these contracts through that integration, retaining diagnostics BEFORE assertions. Then require actual GPU prepared-batch equality, model/device transfer behavior, attention backend/causality with the final collator, gradient/update finiteness, runtime supervised-token counts, memory/offload/throughput behavior, bounded validation and adapter reload. This audit does not establish trainable context or full-document quality and does not authorize restarting feasibility or full training.

Exact commands: set PYTHONUTF8=1, PYTHONIOENCODING=utf-8, CUDA_VISIBLE_DEVICES=-1 before Python; run config/audit.py with host_finetune/.venv/Scripts/python.exe -B; run -m pytest tests/test_tokenization_contract.py tests/test_instruction_eval.py tests/test_instruction_judge.py -q -p no:cacheprovider; then project_pm check-manifest and project_pm check. Manifest/source identities and final checks are retained in this experiment.
