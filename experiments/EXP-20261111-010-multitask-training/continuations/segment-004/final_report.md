# Segment-004 continuation from checkpoint 100

Supervisor status: FAILED. Training status: FAIL.
Stop reason: None.
Global optimizer step: 125. Segment steps: None. Cumulative examples: 2000.
New supervised tokens: None. Cumulative supervised tokens: None.
Tokens/second: None. Duration seconds: None.
Validation losses: 50=2.880375862121582, 100=2.777651786804199
Best checkpoint: {'step': 100, 'loss': 2.777651786804199, 'path': 'C:\\Users\\okevi\\SJSU\\DATA298\\298P\\experiments\\EXP-20261111-010-multitask-training\\continuations\\segment-003\\best_checkpoint', 'inherited': True, 'adapter_sha256': '51ab5dd393d113001fdc8541eecf33adf18d0bdd804fd815bf4c1d1528008979'}.
Final checkpoint: None. Final adapter sha256: None.
Checkpoint records: [].
Resource peaks: {'samples': 275, 'elapsed_seconds': 560.765999999945, 'available_before': 14431498240, 'minimum_available_ram': 5104128000, 'peak_host_consumption': 28350570496, 'peak_commit_fraction': 0.6846040452671094, 'peak_pages_input_per_sec': 286950.10480493744, 'minimum_disk_free': 3580047360, 'peak_gpu_used_mib': 13250.0, 'minimum_gpu_headroom_mib': 3053.0, 'peak_worker_rss': 4558848}.
Checkpoint 100 remains at continuations/segment-003/adapter/checkpoint-100.
The original run_protocol.json resource floors were not rewritten. This run uses config/training_policy.json.
Validation remains the frozen 16 short/medium rows.

AssertionError('configuration round-trip changed fields')
