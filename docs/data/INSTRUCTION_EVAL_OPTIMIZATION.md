# FT-EVAL-OPT-01 — isolated evaluation execution candidate

Status: IMPLEMENTED; CPU validation only. GPU compatibility and throughput are UNVERIFIED.

The live `host_finetune.instruction_eval` and EXP-20261108-010 remain untouched. This runner does not import the old module's main entry point, monkey-patch its process, or rewrite any existing generation. Frozen prompts, seeds 42/43/44, two adapters, 768/384 output limits, temperature 0.7, top_p 0.9, repetition penalty 1.15, v3 rubric/caps and family-level analysis are retained. No dependency installation is needed for the installed training environment.

## Implementation and limits

`host_finetune.instruction_eval_optimized` is a separate entry point. `plan` loads only local tokenizers/configs, never a model. Other modes require BOTH `--execute` and `--gpu-idle-confirmed`; these flags are operator attestations, not reliable automatic Windows WDDM process detection. Never supply them while the current generation/evaluation owns the GPU. Approval of this CPU preparation is not approval to stop the current process or run the benchmark.

The new scorer constructs requests only from task and candidate strings and validates the resulting payload field names. It does not scan normal prose for arm names. It uses the existing v3 sanitization, deterministic caps, request options, judge digest checks and retry policy. This preserves ordinary candidate text; malicious evaluator-directed spans remain subject to the existing v3 policy. No rubric changes or new candidate filtering are introduced.

Prompt rendering/tokenization is cached once per prompt per invocation. It intentionally preserves the old tokenizer call defaults, including its special-token behavior, rather than silently correcting prompt formatting. CPU plan checks parity across both local adapter tokenizers. The frozen metadata `prompt_tokens` value is not a trustworthy actual length (observed values are 2); benchmark selection instead uses freshly tokenized unchanged inputs. Frozen files are never revised.

Batch one preserves the original prompt-major/seed-minor execution order and per-cell reseeding. This is a reference-compatible candidate, not a proven bitwise replay. Batch two groups by task, seed and output budget, sorts by actual input length/id, and left-pads with explicit attention masks. Output extraction starts after the common padded input width. Outputs are trimmed at their first configured EOS, excluding subsequent batch padding; generated token IDs and token count include the terminal EOS. Length-limit and unexpected-short-output stops are distinguished.

Batch two resets the frozen seed ONCE per stable batch. Its rows share the RNG stream. It preserves seed labels and sampling parameters, NOT individual batch-one random draws. Padding, numerical kernels and RNG allocation can change outputs; repetition-penalty handling of padded tokens is another compatibility concern. Do not pool new batch-two results with old batch-one cells as if execution were unchanged. A batch-two restart requires BOTH arms to restart in fresh run directories under the same mode.

## Crash recovery

The authoritative unit is one complete batch file in `raw/batches/`. A payload checksum, execution identity and ordered output-key list are validated on resume. A batch is flushed, fsynced and atomically renamed from a temporary file. An interrupted temporary file is ignored and that whole stable batch reruns; existing completed batches are never overwritten. The schedule is constructed BEFORE completed batches are filtered, so resume does not re-pair requests. Model/adapter/tokenizer/code/package/input changes fail identity comparison.

`writer.lock` prevents concurrent writers. After an abrupt process death it intentionally remains. Only after verifying that its recorded PID no longer owns the run may an operator remove that one stale lock; never remove a live lock. Corrupt completed files fail closed. Do not delete them to make a run appear successful. Interrupted initialization (config without manifest) requires a fresh directory. Atomic rename/fsync reduces process-crash risk; it is not a claim of perfect power-loss durability on all Windows/filesystem configurations.

`raw/generations.jsonl` is an atomic export created after completion, or by repeating the exact completed command. It is not the live progress journal. Watch flushed JSON progress lines and the batch files. Existing legacy JSONL files are never imported into a generation run. Legacy crash recovery remains outside this implementation.

## Measurements

Each batch records generation wall time, pre-write batch wall time, exact output IDs/counts, stop reasons, input lengths, batch membership, peak allocated/reserved CUDA bytes, timestamp and a device-wide nvidia-smi memory/utilization snapshot. It reports aggregate output tokens/sec, not per-sequence latency in a batch. Device-wide snapshots are not process attribution or continuous peak telemetry.

The first batch in each process is flagged cold; model-load time is recorded separately. Summary records total generation and batch wall time, per-task warm rates, peak memory and current session wall time. Batch wall time excludes its own disk commit and telemetry query; current-session time includes loading, batch work and persistence. Summed batch time is not the total lifetime of a resumed run. Compilation/warm-up, generated length and EOS rates must be inspected before comparing speeds. For a matched warm comparison, exclude the UNION of cold-batch keys from BOTH modes, rather than comparing unequal retained cells. Use batch records for this calculation; per-task summary warm populations alone are not guaranteed identical.

Exceptions write `metrics/failure.json` and preserve completed batches. No OOM fallback, automatic smaller batch, precision change or retry is performed. The process stops between batches if device-wide free memory falls below 1.5 GiB. This is not a guarantee against an intra-batch OOM or Windows paging. Observe RAM/paging during the approved benchmark; stop the benchmark (not unrelated processes) if severe paging or instability appears. GPU warnings remain in console output; capture that console if needed. Do not interpret a prepared manifest as a measured result: completion is evidenced by `metrics/summary.json`, required batch population and no unresolved failure.

## CPU validation — safe now

From the repository root:

```powershell
host_finetune/.venv/Scripts/python.exe -B -m host_finetune.instruction_eval_optimized plan
.venv-test/Scripts/python.exe -B -m pytest tests/test_instruction_eval_optimized.py tests/test_instruction_eval.py tests/test_instruction_judge.py -q
python -B -m project_pm check
```

The tests use synthetic tokenizers/results and temporary directories; they do not invoke model inference. The local plan reads both real tokenizers, verifies frozen prompt hash and parity, and rejects any input requiring prompt truncation or a reduced output budget.

## Controlled benchmark — explicit approval and idle GPU required

First decide whether to let the existing run finish or approve a clean pause. No command below stops it. Before proceeding, verify its GPU work has actually ended, no other experiment/judge is using the device, and sufficient RAM/VRAM is available. Preserve the current outputs and record the completion count by task/arm. A benchmark cannot safely be run concurrently to decide whether to stop this same GPU workload.

Use four fresh registered experiment directories. The names below are examples reserved only when executed: if any exists from unrelated work, choose an unused sequence number; use the actual local run date. Never reuse EXP-010. Run sequentially in this order to counterbalance order across adapters:

```powershell
host_finetune/.venv/Scripts/python.exe -B -m host_finetune.instruction_eval_optimized benchmark --arm control --batch-size 1 --run-dir experiments/EXP-20261108-012-eval-control-b1 --execute --gpu-idle-confirmed
host_finetune/.venv/Scripts/python.exe -B -m host_finetune.instruction_eval_optimized benchmark --arm control --batch-size 2 --run-dir experiments/EXP-20261108-013-eval-control-b2 --execute --gpu-idle-confirmed
host_finetune/.venv/Scripts/python.exe -B -m host_finetune.instruction_eval_optimized benchmark --arm independent --batch-size 2 --run-dir experiments/EXP-20261108-014-eval-independent-b2 --execute --gpu-idle-confirmed
host_finetune/.venv/Scripts/python.exe -B -m host_finetune.instruction_eval_optimized benchmark --arm independent --batch-size 1 --run-dir experiments/EXP-20261108-015-eval-independent-b1 --execute --gpu-idle-confirmed
```

Each invocation has 18 metadata-selected prompts (six actual input-length strata per task) and three seeds: 54 outputs. Total: 216. This is a performance/compatibility panel drawn from frozen prompts, not a quality-selection exercise or replacement evaluation. Never inspect judge quality to pick execution mode. Output lengths cannot be stratified beforehand without looking at generated results, so check realized lengths afterward strictly for workload comparability. Do not judge benchmark outputs.

The runner records the execution command, code/adapter/base identities, frozen data provenance, package snapshot, hardware, seed and outputs, and validates its manifest before loading the model. On any failure, do not automatically proceed to the next command. Investigate the recorded exception and warnings without changing benchmark conditions silently. On a clean interruption, repeat exactly the same command to resume its stable batches.

Check all four manifests with `python -B -m project_pm check-manifest <run-directory>/manifest.yaml`, all 54 expected unique output keys in each, all budgets, nonempty masks, stop reasons, observed memory and compatibility warnings. A synthetic CPU test cannot establish backend padding correctness. In the bounded GPU results, check singleton batch-one behavior and padded batch-two outputs for missing rows, early stopping anomalies and unexplained length collapse. If results are ambiguous, the decision is inconclusive; do not claim a speedup.

## Restart decision

No measured speedup exists yet. Current recommendation: CONTINUE unchanged pending an explicitly approved benchmark opportunity.

Let N_t be total required cells by task (1002 complete, 1842 opening, 2646 continuation), R_t the remaining old-run cells at decision time, c1_t measured seconds/cell under batch one, c2_t under batch two, B benchmark/pause overhead, and L restart/model-loading overhead. Use task/arm-specific costs when they differ. Use actual completed-cell throughput as well as output tokens/sec: changing generated lengths can make token throughput misleading.

Estimate:

- Continue generation: T_continue = sum(R_t * c1_t).
- Fresh batch-two restart: T_restart = B + L + sum(N_t * c2_t).
- The same full judge work is common to both choices; include any differential repair/recovery cost separately.

Restart only if BOTH arms pass compatibility and memory gates, the task-weighted speedup is at least 1.25x, AND conservative T_restart is at least 20% AND one hour below T_continue. These are proposed operational thresholds, not statistical significance criteria. With uncertain or variable timing, use slow plausible batch-two costs and fast plausible batch-one costs; if intervals overlap the decision boundary, continue. If the benchmark has already finished, its time is sunk: also calculate the forward-looking comparison without B. Record both figures rather than treating past cost as future work.

Ignoring overhead, restart break-even requires speedup > total/remaining. For 5490 total and 438 already complete, this is >1.087x merely to break even; the margin thresholds above are stricter. Recompute with current completion counts, not this historical snapshot. Equal token/sec is not equal seconds/cell if outputs differ. No quality scores may enter the restart decision.

If approved, full runs use `generate` instead of `benchmark`, one new EXP directory per arm, both with the chosen batch size and the same frozen prompts/seeds. Do not reuse benchmark directories or mix their outputs into the full run. A full restart command is identical to the benchmark form except `generate` and fresh directory names. No restart is authorized by this document.

## Judging saved full outputs after approval

The new `judge` mode handles either two complete legacy arm JSONLs or two full new exports. It requires all 5490 unique frozen keys and exact prompt/task/group/budget metadata, writes a separate registered run, and never changes its input files. It records raw judge responses/timing, request hashes, caps and atomic results. Scoring/retry/empty-output rules and the reference family-bootstrap summary remain unchanged. Persisted invalid judge results remain missing and block ranking; resolving those requires an explicit recorded follow-up, not silent reruns until a preferred score appears.

Example AFTER the current generation has finished and judging is explicitly authorized:

```powershell
host_finetune/.venv/Scripts/python.exe -B -m host_finetune.instruction_eval_optimized judge --generation-file experiments/EXP-20261108-010-instruction-v2-train/raw/generations_control.jsonl --generation-file experiments/EXP-20261108-010-instruction-v2-train/raw/generations_independent.jsonl --run-dir experiments/EXP-20261108-016-eval-judge-fixed --execute --gpu-idle-confirmed
```

This command fixes the guard in its own process. It cannot repair the already running old process in memory. Confirm the old evaluator/judge no longer uses the GPU before launching it. No automatic score caching, judge concurrency, reduced population, changed rubric, or seed removal is introduced.

## Preparation verification

2026-11-08: 29 CPU tests passed (optimized evaluator, reference evaluator and judge). The real local-tokenizer plan verified both adapter tokenizers produce identical inputs for all 915 frozen prompts, with no budget reduction; six actual-length representatives per task were selected. No GPU execution or speedup measurement occurred. Project checker passed with the two known historical warnings.
