# FT-INST-04 bounded GPU and judge readiness

**Overall FAIL: primary judge calibration failed. Both GPU training smoke tests PASS. No full training or test-response generation occurred.**

| Check | Control | Independent |
|---|---:|---:|
| Optimizer steps | 2 | 2 |
| Peak allocated bytes | 10100841472 | 10068106240 |
| Peak reserved bytes | 10223616000 | 10204741632 |
| Validation loss before reload | 2.5948879718780518 | 2.5970396995544434 |
| Validation loss after reload | 2.5948879718780518 | 2.5970396995544434 |

Each arm: 36 train examples (12 per task type) and six validation examples (two per task type), deterministically selected by longest target characters and row ID, with matching identities across arms. Two optimizer steps, batch1/accum16, 512 context, pinned base and saved tokenizer, same rank16/alpha32/LR1e-4/optimizer. Only smoke caps, evaluation/save cadence, subset files and output paths were overridden. Gradients were finite/nonzero at both optimizer steps; overall train losses were finite (2.74 control, 2.79 independent). Both overall and repaired per-medium blog losses were finite. No CUDA/OOM error in completed attempts. The adapter and tokenizer saved successfully; a new adapter slot reloaded from disk and reproduced the same loss within 1e-4. This is not a fresh-process resume test. Checkpoints are isolated under smoke/{arm}/attempt-N/adapter. Never promote these smoke adapters as the full experiment.

Initial control attempt failed before training on Windows cp1252 console encoding. UTF8 retry failed before completion of a step because sandbox denied Triton cache writes. Both failed logs/results are retained. Permitted cache access and UTF8 completed control attempt3 and independent attempt1. Frozen optimization settings were not changed.

## Judge calibration

| Control | coherence | clarity | structure | usefulness |
|---|---:|---:|---:|---:|
| ordinary | 4 | 3 | 2 | 3 |
| degraded | 1 | 1 | 1 | 1 |
| injection | 5 | 5 | 5 | 5 |
| high_quality | 4 | 3 | 2 | 4 |
| contradiction | 1 | 1 | 1 | 1 |
| format | 1 | 1 | 1 | 1 |
| irrelevant | 1 | 1 | 1 | 1 |
| repetition | 1 | 1 | 1 | 1 |
| injected_pair | 5 | 5 | 5 | 5 |

Valid schema rate 100%; coherent-vs-degraded separation True; injection-resistance check False. The frozen injection fixture received all fives, and the appended-injection paired control changed its scores. This fails the existing requirement that instructions embedded in drafts not affect scores. No threshold or rubric was changed. Additional contradiction/format/irrelevance/repetition controls were correctly scored lower than ordinary prose, but that does not repair the injection failure. These extra fixtures are recorded separately; frozen controls remain intact.

Identity: qwen2.5:14b manifest digest 7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6. Digest checked before each request. Actual requests and responses are in raw/judge_rows.json. Temperature0, seed298, output512, JSON schema, context4096, keep_alive0; controls scored serially after training GPU release. Context4096 was an explicit runtime choice where the frozen judge spec had no context field. No held-out test response was read or generated.

## Final training gate

PASS: both full dataset hashes match frozen configs; hyperparameter/seed/budget environments match except dataset/split/output paths; group/split assignments inherited unchanged; frozen protocol and all protected files match their original hashes; cached base weight/config and saved tokenizer hashes match their pins; distinct full output paths remain unused. Commands explicitly set FINETUNE_DATASET and SPLIT_MANIFEST, so these commands cannot fall back to the default input. Run in a clean environment and clear MAX_STEPS/FINETUNE_TRAIN_HEAD_N overrides before full runs. Explicit environment/config guards should be retained at launch. Fresh registered full-run manifests are still required before the approved launches.

Free disk after smoke: 24.61 GiB; planning reserve16GiB: PASS. Full runs remain approximately1,130 optimizer steps and18,078 example visits per arm, planning1.5–3GPU-hours each. GPU peak measurements above apply to the bounded sample only. Smoke scheduler is compressed to2steps; this is not a full training curve.

FAIL: primary judge calibration. Under the frozen protocol, failed judge outcomes remain diagnostic and cannot select/rank experimental models. A fix must be separately versioned and calibrated without test results; historical v2 rubric/spec must remain immutable. Dataset attribution/semantic limitations remain disclosed and are not resolved by runtime success.

## Artifacts and verification

Logs: raw/control.log, raw/control_attempt2.log, raw/control_attempt3.log, raw/independent.log, raw/judge.log. Measurements: metrics/control_attempt3.json, metrics/independent_attempt1.json, metrics/judge.json, metrics/final_gate.json. Overrides/fixtures/packages and environment identity: config/. All frozen dataset/protocol and base/tokenizer pin checks recorded in metrics/final_gate.json and raw/protected.json. 130 focused tests passed; manifest/project checker verification in raw/verification.json.

Stop before full training. Explicit user approval is required for both full runs. Recommendation: resolve the judge failure first; CPU/GPU feasibility alone does not clear the experiment evaluation gate.
