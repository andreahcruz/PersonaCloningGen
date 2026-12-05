# Segment-006 continuation from checkpoint 100

Supervisor status: COMPLETED. Training status: PASS.
Stop reason: None.
Global optimizer step: 250. Segment steps: 150. Cumulative examples: 4000.
New supervised tokens: 1763553. Cumulative supervised tokens: 2986457.
Tokens/second: 711.9264818503533. Duration seconds: 2531.1980769634247.
Validation losses: 50=2.880375862121582, 100=2.777651786804199, 150=2.7224552631378174, 200=2.7068326473236084, 250=2.7042057514190674
Best checkpoint: {'step': 250, 'adapter_sha256': '11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed', 'path': 'best_checkpoint', 'status': 'PASS', 'verified': True, 'loss': 2.7042057514190674, 'reloaded_loss': 2.7042057514190674}.
Final checkpoint: adapter\checkpoint-250. Final adapter sha256: 11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed.
Checkpoint records: [{'step': 125, 'adapter_sha256': '6bcf5e0cdab24e90da62d375e6a8497fc7d11138a4981467e4ce51878939c98b', 'path': 'adapter\\checkpoint-125', 'status': 'PASS', 'verified': True}, {'step': 150, 'adapter_sha256': '29f9b5e173f2c27383dc48e425f78cfb176025d2bc2a2a28e4170cb67db47747', 'path': 'adapter\\checkpoint-150', 'status': 'PASS', 'verified': True, 'loss': 2.7224552631378174, 'reloaded_loss': 2.7224552631378174}, {'step': 175, 'adapter_sha256': '8ca4c95338c80851bbf0b4d221c0dbe460130f62b6c6456cde221ae4116182e1', 'path': 'adapter\\checkpoint-175', 'status': 'PASS', 'verified': True}, {'step': 200, 'adapter_sha256': 'cc9c37b5690462cbc3a245c48f0f4e07723b9cf0b6bd3fbcd653cd360b613aa9', 'path': 'adapter\\checkpoint-200', 'status': 'PASS', 'verified': True, 'loss': 2.7068326473236084, 'reloaded_loss': 2.7068326473236084}, {'step': 225, 'adapter_sha256': '944cc98864bf7e5ea03f848703e8bd8e304ac4ad20fbf34e8d2d48b09de7b431', 'path': 'adapter\\checkpoint-225', 'status': 'PASS', 'verified': True}, {'step': 250, 'adapter_sha256': '11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed', 'path': 'adapter\\checkpoint-250', 'status': 'PASS', 'verified': True, 'loss': 2.7042057514190674, 'reloaded_loss': 2.7042057514190674}].
Resource peaks: {'samples': 1249, 'elapsed_seconds': 2554.109999999986, 'available_before': 12798480384, 'minimum_available_ram': 386707456, 'peak_host_consumption': 33067991040, 'peak_commit_fraction': 0.846004821747167, 'peak_pages_input_per_sec': 235743.33569446686, 'minimum_disk_free': 2235236352, 'peak_gpu_used_mib': 15623.0, 'minimum_gpu_headroom_mib': 680.0, 'peak_worker_rss': 4567040}.
Checkpoint 100 remains at continuations/segment-003/adapter/checkpoint-100.
The original run_protocol.json resource floors were not rewritten. This run uses config/training_policy.json.
Validation remains the frozen 16 short/medium rows.
