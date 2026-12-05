# Storage cleanup report

Date: 2026-11-25. Local clock. Drive C: holds this repository.

This cleanup removed proven duplicate and resume-only files. It left experiment directories, metrics, notes, generated outputs, trainer states, selected adapters, the train-only Chroma index, and the official Model F snapshot in place. No experiment conclusion or numeric result was edited.

The per-file ledger is `docs/project/storage_cleanup_deleted.jsonl`.

## Disk space

| Measurement | Value |
|---|---|
| C: free before cleanup | 0.86 GB (Get-PSDrive, rounded to 0.01 GB). Capacity 930.4 GB. |
| C: free after cleanup | 42.90 GB (46,059,929,600 bytes) |
| Recovered | 42.04 GB |

Exact bytes are recorded for every deletion except the optional GGUF zip, whose length was displayed as 4.51 GB at deletion. Sum of exact ledger bytes is 40,293,263,456 (37.53 GB). Adding that 4.51 GB display gives 42.04 GB, which matches the change in free space.

D: had 85.06 GB free and E: had 1,221.93 GB free. Nothing was moved to those drives.

No training, indexing, or evaluation process was running. Ollama was serving and was left running. It was not using the deleted files.

## What was deleted

### Archives whose extracted contents remain

| Path | Size | Why it was safe |
|---|---|---|
| `deployment_handoff/relabel-optional-gguf-20261005.zip` | 4.51 GB displayed | The GGUF CRC32 matched `host_finetune/output/lemkin-relabel_gguf/Meta-Llama-3.1-8B-Instruct.Q4_K_M.gguf`. `README.md` and `SHA256SUMS` were extracted to `deployment_handoff/relabel-optional-gguf-20261005-preserved/`. The same GGUF remains inside `relabel-aws-handoff-20261005.zip`. |
| `host_finetune/output/lemkin_lora_r32.zip` | 1,702,812,984 bytes | Every zip member CRC32-matched the extracted `lemkin_lora_r32` directory. The directory remains. |
| `host_finetune/output/lemkin_lora_repaired.zip` | 856,952,482 bytes | Every zip member CRC32-matched the extracted `lemkin_lora_repaired` directory. The directory remains. |

### Resume state from finished runs

354 files, 10,467,570,942 bytes (9.75 GB): `optimizer.pt`, `scheduler.pt`, and `rng_state.pth`.

Each file sat in a directory that still contains `adapter_model.safetensors`. None were Git-tracked. None were hardlinked. No authorized resume is open: checkpoint 250 training recorded `relaunch: false`, and later runs are finished comparisons. Trainer state, adapter configs, and loss history stayed in those directories. Training cannot be resumed from those checkpoints without a new optimizer.

### Byte-identical extra adapters inside one run

154 files, 24,196,583,232 bytes (22.53 GB).

SHA-256 was computed for 358 weight files. Inside one run directory, extra copies of the same adapter were deleted. The surviving path is the final adapter, the root `adapter_model.safetensors`, or the checkpoint file when that was the only primary copy. `best_metrics` folders often repeated one checkpoint under `eval_loss`, `eval_loss_average`, and `eval_loss_blog`. Those repeats were removed. Control and independent arms were kept as separate runs even when a one-step smoke hash matched. Transfer copies were kept. Hardlinked base-model shards were not deleted, because removing a hardlink does not free the Hugging Face blob.

### Duplicate LightRAG graph and vector files

20 files, 3,069,156,740 bytes (2.86 GB).

These four names were SHA-256-identical across the official snapshot and several experiment query folders: `graph_chunk_entity_relation.graphml` (`aa73d7681b12`), `vdb_chunks.json` (`221f7c554c16`), `vdb_entities.json` (`9156fbfb5258`), `vdb_relationships.json` (`30301f455130`). Copies were removed from:

- `experiments/EXP-20261102-004-model-f-frel-smoke/raw/lightrag_query/`
- `experiments/EXP-20261103-001-model-f-source-unified-panel/raw/lightrag_query/`
- `experiments/EXP-20261103-002-model-f-desc-unified-panel/raw/lightrag_query/`
- `experiments/EXP-model-f-desc-vs-rel-32/raw/lightrag_query/`
- `experiments/EXP-model-f-quick-pilot/raw/lightrag_query/`

`kv_store_llm_response_cache.json` was a different hash in the snapshot and the live store, so every response cache was kept. Generations and judge files were kept.

## Evidence that remains

- Checkpoint 250 adapter, SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, at `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/`. Recovery checkpoints 200 and 225 and `best_checkpoint` are still there.
- Relabel adapter `host_finetune/output/lemkin_lora_relabel/adapter_model.safetensors`, SHA-256 `850e9aa88d04fa4e7c9490d5d974715c8a1018c47c7ada340d642b4b2afea530`.
- Train-only Chroma `host_finetune/output/chroma_lemkin_train_only/chroma.sqlite3`.
- Official Model F snapshot `artifacts/lightrag/model_f/storage_expand_v1_snapshot/` and the live store `storage_expand_v1/`.
- Frozen panel `experiments/EXP-20261102-001-model-f-unified-panel/`, including its LightRAG query copy.
- Gold set `data/openai_ft/lemkin_gold_eval.jsonl`.
- Llama 3.1 8B base shards, one physical copy hardlinked from the Hugging Face cache into the three experiment `base_mount` directories.
- Final and intermediate adapters whose weights were not byte-identical to a kept copy in the same run. That includes the October adapter family, the instruction-v2 arms, DPO adapters, and the November literature-wave runs.
- Deployment zips `relabel-aws-handoff-20261005.zip` and `relabel-aws-handoff-core-20261005.zip`. Their Chroma `sqlite` CRC did not match the live database, and the core zip is the cited index package in `docs/evaluation/examples/data/retrieval_by_medium/SOURCES.md`.

`experiments/README.md` now points here so a later reader can tell retained adapter paths from removed duplicate weights and optimizer states.

## Experiments kept whole

Every registered experiment directory remains. Poor, old, and superseded runs were kept because their metrics, samples, and final weights are still evidence. The literature-wave runs through `EXP-20261125-015` were not pruned beyond the duplicate-adapter rule, and that rule did not remove a unique adapter.

Merged weights that failed a byte-identity test were kept: `lemkin-relabel/model.safetensors` (14.96 GB), the `lemkin-repaired` shards (about 15 GB, different from the base-model shards), and the Q4 and BF16 GGUF exports (the three 4.58 GB Q4 files have different hashes).

## Integrity

- Required paths listed above exist.
- `git diff --diff-filter=D` listed no tracked deletions.
- Pre-existing dirty tracked files were already dirty before this cleanup and were not part of it.
- `python -m project_pm check` after phase 2 exits 0 with the two known unregistered Model F warnings. `EXP-20261125-016` through `EXP-20261125-020` now have incomplete manifests from the operational fix that followed phase 1. Phase 2 did not edit those directories.

Resume from a deleted optimizer state is no longer possible. Reported adapter hashes still resolve for checkpoint 250 and the relabel adapter.

## Remaining large consumers

Project logical sizes before cleanup counted hardlinks more than once. The base-model shards are one ~15 GB blob with four links (Hugging Face cache plus three `base_mount` directories).

Still large inside the repository:

| Location | Approximate size | Disposition |
|---|---|---|
| `host_finetune/output/lemkin-relabel/model.safetensors` | 14.96 GB | Kept. Merged relabel weights. Adapter also remains. |
| `host_finetune/output/lemkin-repaired/` shards | 14.96 GB | Kept. Not the base-model hash. |
| Q4 and BF16 GGUF exports | about 18 GB | Kept. Same-size Q4 files were not byte-identical. |
| `host_finetune/output/lemkin-clone/` plus clone GGUFs | about 7 GB | Kept. Early merged export still referenced by local conversion scripts. |
| `.git` loose objects | 8.62 GiB | Left untouched. |
| `host_finetune/.venv` | 5.81 GB | Left untouched. |
| `deployment_handoff` zips that remain | about 5.4 GB | Kept. Chroma bytes differ from the live index. |
| `artifacts/lightrag` official snapshot and live store | about 2 GB combined | Kept. |
| `artifacts/refactor` | about 3.1 GB | Kept. See approval list for identical processed copies. |

## Approval candidates

These were not deleted. Each needs a human decision because it sits outside the proven-duplicate rule, is shared, or is a weight that would have to be merged or downloaded again.

1. The duplicate Unsloth BF16 Instruct checkout was removed in phase 2 after a byte comparison. The Meta Instruct checkout, the non-instruct base, and the 4-bit checkpoint-250 base remain.
2. The pip download cache was cleared in phase 2.
3. Git loose objects, 8.62 GiB, plus 1.18 MiB of garbage (`tmp_obj_LCFtaM`). `git gc` was not run.
4. Ollama update installer `AppData\Local\Ollama\updates_v2\...\OllamaSetup.exe`, 1.82 GB. Local Ollama model storage itself was about empty in `.ollama`.
5. `C:\Users\okevi\AppData\Local\Temp`, 1.10 GB. Not inspected file by file.
6. Identical processed copies under `artifacts/refactor/spark_v2/` (fit rows, nopromo rows, balance rows, `indexed.jsonl`, `vectors.f32`, and the relabel `dataset.jsonl`). Extra copies are on the order of 0.7 GB. One copy of the relabel dataset also lives in `experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl`.
7. Three `_production_readonly_copy` Chroma trees. Vector bins match the live train-only index and `chroma.sqlite3` does not, so they may be an older snapshot.
8. Re-merging `lemkin-relabel` or `lemkin-repaired` from the kept adapters would be a separate decision. Those merged files are not byte-duplicates of the base, and rebuilding them needs GPU memory and several GB of free space.

## Uncertainties

- Naive directory totals over-counted the hardlinked Llama base by about 30 GB. That space was never three separate copies.
- The optional GGUF zip length is known to 0.01 GB, not to the byte, because the exact length was not written into the ledger before the file was removed.
- Unique checkpoint steps that are not the reported final adapter are still on disk. They are recoverable weights for those steps. They were kept because they are not duplicates.
- Deleting optimizer states is irreversible for exact resume. Adapter weights for those runs remain.

## Phase 2 — 2026-11-25, later the same evening

`EXP-20261125-016` is generating. Two Python processes started at 21:22 are running `experiments/EXP-20261125-016-cpe-panel/config/generate.py`. At the end of this phase the draft file had 37 rows. The script stops scoring until it has 96. `EXP-20261125-017` through `EXP-20261125-020` have scripts and incomplete manifests, and no result files. Ollama is still serving. This phase did not stop those processes and did not edit those experiments.

The two Model F warnings are the directories named in `state.json` `known_unregistered`: `EXP-20261103-001` and `EXP-20261103-002`. They are recorded as unregistered on purpose. Their generations were not given new manifests in this phase.

| Measurement | Value |
|---|---|
| C: free before phase 2 | 42.80 GB (45,956,337,664 bytes) |
| C: free after phase 2 | 73.51 GB (78,930,030,592 bytes) |
| Recovered in phase 2 | 30.71 GB |
| Cumulative recovered from the 0.86 GB start | about 72.7 GB of free space gained |
| 100 GB free target | Not reached. The next large files are merged weights, GGUF exports, and unreachable Git objects. |

### Removed in phase 2

| Path | Size | Why it was safe |
|---|---|---|
| `C:\Users\okevi\AppData\Local\pip\Cache` | 16,911,761,408 bytes | `python -m pip cache purge` removed 2,707 download-cache files. The project virtual environments and installed packages stayed. |
| `unsloth/Meta-Llama-3.1-8B-Instruct` revision `a2856192dd7c25b842431f39c179a6c2c2f627d1` | 16,060,581,521 bytes | The four weight shards and the index were byte-identical to `meta-llama/Llama-3.1-8B-Instruct` revision `0e9e39f249a16976918f6564b8830bc894c89659`. Each shard had `nlink` 1. The differing `config.json` and `generation_config.json` were copied to `docs/project/preserved_hf_configs/unsloth-Meta-Llama-3.1-8B-Instruct-a2856192/` before `huggingface_hub` deleted the revision. |

After deletion, the Meta Instruct shard, the non-instruct base shard (`nlink` 4), the 4-bit checkpoint-250 base, and checkpoint 250 were still present. `git diff --diff-filter=D` listed no tracked deletions.

### Kept after inspection

- `meta-llama/Llama-3.1-8B` revision `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`. Training for EXP-20261116-001, EXP-20261116-002, and EXP-20261122-008 uses it, and the experiment `base_mount` folders are hardlinks to it.
- `meta-llama/Llama-3.1-8B-Instruct` revision `0e9e39f249a16976918f6564b8830bc894c89659`. It is the surviving full Instruct checkout and the tokenizer source for those runs.
- `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. The running generator and checkpoint 250 load this snapshot.
- TinyStyler, T5, Pegasus, fullstop, and Style-Embedding. November experiments load them.
- Flickr30k, CLIP, BLIP, RoBERTa, and sentiment models. This repository does not own them.
- `meta-llama/Llama-3.2-3B` revision `13afe5124825b4f3751f836b40dafda64c1ed062`, 5.99 GB. No experiment path loads it. It was left because it may belong to another project. The 3B Instruct cache has a tokenizer and no weights.
- `host_finetune/output/lemkin-relabel/model.safetensors` (16.06 decimal GB) and the `lemkin-repaired` shards. `merge_and_export.py` documents a bf16 merge, and its default output is `lemkin-clone`, not these two directories. The relabel config records `transformers_version` 5.5.0 and `unsloth_fixed: true`. A new merge would not be guaranteed to match these files. The Q4 GGUF files were built from them, and a different quant would need the bf16 weights. Current checkpoint-250 inference does not load them. They stay.
- All six GGUF files. The three 4.58 GB Q4 files have different hashes and different parent adapters. The clone GGUF files are the smaller, known-bad conversion described in `merge_and_export.py`. They are not copies of the relabel GGUF. Ollama tags were not deleted.
- Both AWS handoff zips.

### Git, read only

`git count-objects -vH`: 5,669 loose objects, 8.62 GiB, 524 packed objects, pack size 2.36 MiB, one 1.18 MiB garbage file. Git LFS is installed. Two LFS pointers are tracked (`lemkin_lora_r32` and `lemkin_lora_repaired` adapters) and `.git/lfs/objects` is 0.47 GB. One worktree. No Git process was running.

`git fsck --unreachable` listed 2,582 unreachable objects, including the two blobs of 3,183,993,792 and 3,175,654,728 bytes. Those blobs are `lemkin-clone/model.safetensors` and `lemkin-bf16.gguf` inside dangling GitHub Desktop stash commits (`On etl_jasonl`, `index on etl_jasonl`, `index on etlpipeline`, `index on QLoRAFT`). The same trees also hold `lemkin_lora` checkpoints and `lemkin_lora_stash` adapters. Those commits are not on `codex/ft-mtask-01`. No reflog expiry, prune, or repack was run.

A later compaction, only after you approve it, can be `git gc --prune=now` once those stash trees have been extracted or you accept losing them. Do not use history rewrite. Packing the reachable objects alone will not recover the 8.62 GiB, because that size is the unreachable loose objects.

### Still needing approval

1. Unreachable Git objects, 8.62 GiB, including stash snapshots of clone weights and older `lemkin_lora` adapters. Pruning drops those snapshots.
2. Merged `lemkin-relabel` and `lemkin-repaired` weights, about 30 GB together, if you accept that a future re-quant would re-merge from the kept adapters and the Meta Instruct checkout.
3. `meta-llama/Llama-3.2-3B`, 5.99 GB, if you confirm no other project uses it.
4. Flickr30k and the vision and sentiment caches, about 12 GB, if they are not needed outside this repository.
5. The clone merged file and clone GGUF files, about 7 GB, if the written failure note is enough and the dangling Git copies can go too.
6. Ollama installer, 1.82 GB, and Temp, 1.10 GB.
7. The duplicate Spark files, about 0.7 GB, and the three readonly Chroma copies.
