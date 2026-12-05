# Scoped checkpoint-50 adapter restoration diagnosis

FT-MTASK-05 / EXP-20261111-010 / diagnoses/adapter-001. Status: implementation and CPU fixture tests pass; full-checkpoint verification blocked by unchanged startup RAM gate. No continuation launched, no optimizer updates, no model forward, validation generation, or judging.

## Cause and scope of evidence

The original equality function in config/resume_contract.py requires identical tensor dtype and shape in addition to exact values. Installed Transformers trainer.py:3393 loads the active adapter with is_trainable=True but omits autocast_adapter_dtype. Installed PEFT peft_model.py:1330 defaults that public argument to True; its documented behavior promotes BF16/FP16 adapters to FP32, and :1488 invokes the dtype conversion. The existing Unsloth worker uses that Trainer loading path. No dependency source was modified.

A tiny CPU Llama/PEFT fixture with all seven projection groups reproduced category A: all14 BF16 tensors became FP32. Names and shapes matched; a lossless FP64 comparison found exact numeric equality, zero differing elements and maximum absolute difference0 for every tensor. No rounding, mapping error, missing/unexpected tensor or changed numeric value occurred in this fixture. Representative q_proj.lora_A.weight shape[16,32] and q_proj.lora_B.weight shape[32,16] both showed BF16-to-FP32 promotion with zero difference. Full per-tensor fixture evidence is metrics/tiny_cpu_dtype.json.

This confirms the library mechanism, not the actual full-model mismatch. The previous segment-002 did not record per-tensor differences, and this attempt's full-model worker did not start. Therefore categories B–E cannot yet be excluded for the actual448 checkpoint tensors. Do not claim the full-model root cause or exact restoration has been demonstrated.

## Smallest correction

config/adapter_diagnosis.py implements restore_adapter_exact(model, checkpoint), calling the public model.load_adapter(..., adapter_name='default', is_trainable=True, autocast_adapter_dtype=False) on the original BF16 adapter before optimizer/RNG restoration. It requires matching original dtypes and checks exact names, shapes, dtypes and values afterward. It does not silently cast an already-promoted adapter or weaken comparison tolerance. All14 fixture tensors pass exact equality and preserve trainable Parameter object identities. No library patch, installation or version change.

The isolated diagnostic harness is prepared to compare all448 actual tensors, optimizer reference identities/state mapping, scheduler, RNG, step50 and cursor800, then reproduce the original loader behavior in disposable memory. Forward, optimizer step, evaluation and model-save operations are forbidden. It exits without continuing ft.main's normal save path. This harness is implemented, but its full-model checks are NOT RUN.

## Verification

Six CPU resume tests pass: real checkpoint50 optimizer counters, scheduler50 and original250-step/eight-warmup horizon, RNG structure; CPU RNG restoration; frozen plan offset800; synthetic update51 resume equivalence (tiny CPU test only); proposed boundary eligibility; no CUDA initialization. The additional CPU dtype fixture passes with14 exact corrected tensors. These tests do not establish bitwise equivalence to discarded original GPU updates.

Full GPU restoration, actual optimizer-reference compatibility under the corrected loader, and full-model RNG/global-step checks remain pending. Earlier segment-002 restored optimizer/scheduler/RNG/progress successfully before failing adapter equality, but those results are not transferred as proof for the new correction.

Live startup RAM samples:15.146797 and 15.153625GiB; required16GiB; minimum shortfall:0.853203GiB (916,119,552 bytes). The supervisor recorded BLOCKED/startup_ram and model_worker_started=false. Second paging sample was1625.35 pages/sec; the sustained-paging runtime condition was not evaluated because no worker launched. No resource policy was weakened or user application terminated.

## Preservation and changed files

All112 protected original/prior-attempt artifacts match their before hashes. Checkpoint50, best copy, training logs, EXP007 data/plan, frozen configurations and previous recovery evidence are intact. No existing model/adapter was saved or modified. The only saved weights are a new tiny synthetic CPU fixture inside this diagnosis namespace.

New files are confined to diagnoses/adapter-001: copied frozen helper configuration, the diagnostic worker, adapter_diagnosis.py, test_dtype_cpu.py, manifest, resource evidence, tests, and reports. docs/project/state.json, tasks.json and HANDOFF.md record the blocked verification state. The production training implementation and prior continuation workers are unchanged.

## Readiness

Exact full checkpoint restoration: NOT YET DEMONSTRATED. Original checkpoint50 remains the recovery source; no new checkpoint exists. Checkpoint50-to100 continuation is not yet technically cleared. Next action is the same no-training full-model diagnostic under a fresh passing live preflight in a new namespace, retaining strict448-tensor equality and optimizer references. Do not launch training on the strength of the CPU fixture alone.
