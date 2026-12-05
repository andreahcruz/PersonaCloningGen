# FT-LCTX-03 — UTF-8 repaired; tokenization guard stopped baseline

Experiment: EXP-20261110-002-long-context-feasibility.
Status: UTF-8 repair TESTED; baseline FAIL on tokenization equality guard; training-capacity result INCONCLUSIVE.

## Repair and CPU checks

The launcher sets PYTHONUTF8=1 and PYTHONIOENCODING=utf-8 BEFORE starting the supervisor. The supervisor passes both values in the worker environment BEFORE Popen. No Unsloth file, Unicode logging or model was patched. config/cpu_checks.py verified two nested processes writing emoji-prefixed messages to redirected output. raw/utf8_subprocess.log retains the messages. Runtime raw/encoding_run.json and raw/512_encoding.json confirm UTF-8 stdout/stderr and utf8_mode=1. The previous Unicode failure is repaired.

CPU TRL collation tests verified a single sequence retains token order and assistant-label alignment, with positions 0..L-1 and no attention_mask. Two synthetic sequences reset positions and mask each position-zero label. These CPU checks do not prove GPU attention isolation. Installed Unsloth automatically enables padding_free with packing=False and injects packed_seq_lengths. It was retained. Under actual microbatch1 there is only one document per forward pass, so cross-document attention isolation is not exercised. Position-zero masking is in the already-masked prompt and should not remove target tokens; actual supervised counts and EOS checks were not reached.

## Execution and stop

Resource and pin preconditions passed: no Python training/evaluation jobs, approximately 18.66 GiB available RAM, 1376/16303 MiB device use, and 16.77 GiB free disk at prepare. All pinned base/tokenizer files matched EXP-006. Three fixed-stack optimizer updates per stage were planned, each with 16 repeated microbatches of one real training document. Validation assignments were preserved. No synthetic capacity sequence was used.

The 512 baseline loaded the model and constructed the trainer. Unicode logging succeeded. The harness then rejected unequal prepared/reference input IDs before training, with AssertionError('unexpected truncation or tokenization change'). It completed ZERO forward/backward/optimizer steps. Escalation stopped; 2048,4096,8192,16384 remain unattempted/INCONCLUSIVE. The baseline is FAIL as an execution/correctness-gate outcome, not proof that a 512-token model cannot train.

CPU-only investigation reproduced an extra leading BOS under add_special_tokens=True: the canonical 508-token chat becomes 509 tokens, exactly [BOS]+canonical, retaining the complete target. Installed Unsloth preprocessing has a branch selecting special-token insertion based on first text/template detection. This is a plausible explanation for the guard failure. Actual worker token IDs were not saved before assertion, so attribution is not conclusive; do not label the failure confirmed truncation or confirmed target loss. The harness comparison was stricter than the installed preprocessing convention and should have been CPU-validated against that convention before execution.

## Measured startup resources

- Stage wall time: 17.422 seconds; no steady-state steps.
- Peak sampled total device VRAM: 8991 MiB (8.780 GiB).
- Minimum sampled dedicated GPU headroom: 7312 MiB (7.141 GiB).
- Minimum available host RAM: 12958961664 bytes (12.069 GiB).
- Peak commit: 39978803200 bytes (37.233 GiB), below 90% of limit.
- Peak page-file use: 864550912 bytes (0.805 GiB).
- Peak Memory Pages Input/sec: 4614.74; includes mapped-file faults and is not proof of page-file thrashing. No sustained paging stop triggered.
- PyTorch allocated/reserved peaks: unavailable because step instrumentation never began.
- Training tokens/sec, optimizer-step duration, finite losses/gradients, parameter updates, actual masking/EOS coverage, activation offloading, validation and adapter save/reload: NOT REACHED.

Startup reported FA2=False and Xformers=0.0.35, matching the known reference fallback; expandable_segments remains unsupported. No runtime attention kernel was exercised by a forward pass. Source inspection shows padding-free sequence metadata is consumed by the attention dispatcher, but kernel correctness is unverified in this run. CPU check also reported an optional torchao C++ extension incompatibility with torch2.10; no dependencies were upgraded.

## Feasibility and coverage

Largest verified training sequence: none from this run. 8K and16K did not pass because they were not attempted. No full-document training context is recommended yet.

Length-only prior audit: 24235 eligible written documents; 23877 fit2048, 24198 fit4096, 24233 fit8192, and all fit16384 under audited prompts. Two blogs exceed8192. These counts are not measured trainability or verified authorship admission counts. The actual longest written train example remains13494 canonical chat tokens (possibly13495 under extra-BOS preprocessing), well under16384, but was not executed. Blog bylines remain unverified. Long-stage validation selection is1552 tokens and would not stress maximum-context validation.

Proposed next step: a CPU-only preprocessing contract repair that explicitly records actual prepared IDs and distinguishes an allowed existing leading BOS from any missing/reordered target tokens. Preserve current training preprocessing and hyperparameters; do not silently remove/add model tokens. Verify assistant offsets, every target label, final EOT, position IDs, sequence lengths and no truncation against the actual prepared dataset before another separately approved baseline. Do not disable padding-free absent a demonstrated defect. No stage was retried in this experiment.

## Integrity and checks

raw/integrity_after.json confirms all104 protected files across EXP-007, EXP-010 and both failed feasibility attempts unchanged. metrics/summary.json lists all planned contexts. No model deployment, full-corpus training, package upgrades, commits or unrelated process termination occurred. Worker exited; post-run GPU snapshot was1362/16303 MiB and3% utilization, with no Python processes observed. Manifest/project checks pass with the two known historical warnings.
