# FT-INST-02 CPU readiness review

Verdict: NOT READY. No training, GPU inference, judge evaluation or commit occurred. EXP-20261108-005 and all historical experiments remain untouched.

## Review evidence

102 deterministically selected training examples: 34 complete posts, 34 openings, 34 continuations. Selection sorts row IDs by SHA-256 within task type; no test body was semantically reviewed. raw/sample_review.jsonl contains full paired instructions/targets and individual screen flags. This was an agent text screen using displayed titles and target passages, not authenticated authorship review or a comprehensive semantic acceptance of every full document. 34 examples require further review; this balanced sample is not prevalence-weighted.

Titles generally identify the article subject. They do not specify sufficient facts to reconstruct financial reports, chart-dependent posts or third-party interviews. Metadata independence does not imply factual independence or reliable author attribution. Examples: row 2379 has a third-party Bonfire speaker perspective; row 3627 supplies only “How?” before an answer beginning “AI transformed them”; row 671 has a clipped previous-context word. Promotional/roundup material includes rows 10004, 10021 and 10590. Chart-dependent rows include 7614 and 5803. These are review candidates, not automatic deletions. Prior target-prefix zero is a lexical check and is not a semantic validity certificate.

Both arms should receive exactly the same approved exclusions in a NEW derivative if this review changes eligibility. Never edit v1, reassign groups, invent missing context, or expand target scope. Continuation predecessors should be traced through the original repaired-row lineage before admission; merely retaining an existing quote is insufficient. A reviewed group-level context/attribution policy is the next concrete data gate. The dataset is mostly continuations and cannot support a claim of full-post training optimization.

## Mechanical checks and pins

Full paired replay passed: 11,187 identical targets/task types, 9,261 train / 965 validation / 961 test; identical source-parent and stored-group ownership; both sequences at most 512; identical supervised token IDs including EOT. The earlier duplicate analysis establishes lexical split safety only; broader semantic/source-family independence remains limited. Test token counts were checked mechanically; test prose and outcomes were not used to tune either model. Validation alone selects checkpoints; validation-based selection is intentional, not an untouched final evaluation.

5,958 training instructions differ between arms, but only 326 historical prefix matches are removed. The intervention therefore also restores full titles and changes wording/punctuation; interpret it as instruction-construction quality, not a pure binary leakage ablation.

Base repo: unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit. Exact cached revision: f15c379fb32bb402fa06a7ae9aecb1febf4b79ec. config/pins.json records the local snapshot path and SHA-256 of the weights/config plus saved Relabel tokenizer JSON/config/chat template. The same saved tokenizer is explicitly loaded for both arms, so future training matches preparation. No network or weight loading was required. This pins new runs; it does not retrospectively prove the original Relabel base revision. Offline execution is specified.

## Necessary implementation fixes

finetune.py accepts HF_MODEL_REVISION in both loading branches, a local FINETUNE_TOKENIZER_PATH override, and EVAL_BATCH_SIZE (default remains 8; planned arms use 1). best_metric_checkpoints.py wraps per-medium compute_loss in torch.no_grad plus the trainer precision context. This removes evaluation autograd allocation and retains precision handling. Synthetic CPU tests verify no-grad/precision behavior and restored state. Actual GPU OOM resolution is unverified. No LoRA or training optimization hyperparameter changed.

## Locked proposal and approval gate

config/control.json and independent.json hold identical proposed optimization settings, seed42, cosine/warmup0.03, clipping0.3, validation-loss checkpoint selection, r16/alpha32, LR1e-4, two epochs, batch1/accum16, 512 context, packing off. Dataset/split and fresh artifact output paths differ. Exact draft PowerShell commands are in config/control_command.txt and independent_command.txt. They are documentation only and must not be executed while readiness fails. No GPU job was launched.

config/evaluation_protocol.json specifies the primary blinded paired writing-quality outcome, secondary style/factual/format/repetition/BERTScore/loss outcomes, paired family-bootstrap analysis (10,000 draws, seed298, 95% CI), generation seeds42/43/44, temperature0.7, top_p0.9, repetition penalty1.15, retrieval off, context2048. Whole-post max output768 is primary; opening/continuation max384 are separate secondary task strata and never pooled as whole posts. Judge proposal is Qwen2.5:14b, temperature0, seed298, output512, randomized anonymous A/B order. Its exact Ollama digest, calibration artifact, frozen final prompt file and hashes remain pending and must be recorded before evaluation. Prompt construction must use metadata only and verified previous context, identical across models. The gold benchmark remains a reused DEC-012 comparison benchmark with known exposure; it is not an independent final test and is not a model-selection set. No test result may alter either model or protocol.

Expected workload: 18,522 training example visits and approximately 1,158 optimizer steps per arm. Planning estimate 1.5–3 GPU-hours per arm; not measured. Historical RTX5070Ti 16GiB training succeeded at this train batch/context/rank. Plan evaluation batch1 and no-grad, exclusive GPU use, no judge resident during training. Reserve 8–16 GiB additional disk total, excluding the cached 5.31GiB base; custom best-metric checkpoint copies are unrotated. Current free space was about 28.5GiB. Adapter parameter storage is roughly 80MiB at 16-bit or160MiB at32-bit; optimizer and retained checkpoints dominate the estimate. No merged model or GGUF export is planned. Fresh checkpoint paths are recorded under this readiness run's future_runs/{arm}/adapter; actual training must receive new registered run manifests before starting, rather than write into this completed readiness run.

## Remaining gates

1. Review context/attribution policy and create a matched v2 only if eligibility changes; preserve historical v1.
2. Finish semantic acceptance beyond the 102-example text screen, including lineage checks of previous context.
3. Freeze final evaluation prompt artifacts and judge identity/calibration before scoring; test stays unopened for tuning.
4. Separately authorize a bounded GPU feasibility check, then authorize both full training runs explicitly.

125 focused tests passed. Manifest and project-state checks pass with the two historical warnings. No readiness approval is requested while these gates remain unresolved.
