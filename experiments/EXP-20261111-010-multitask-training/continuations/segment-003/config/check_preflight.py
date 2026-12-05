import importlib.util
import json
from pathlib import Path
root = Path(r'experiments/EXP-20261111-010-multitask-training/continuations/segment-003/config')
spec = importlib.util.spec_from_file_location('segment_resources', root / 'resources.py')
resources = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resources)
resources.resources()
sample = resources.resources()
checkpoint = Path(r'experiments/EXP-20261111-010-multitask-training/adapter/checkpoint-50')
size = sum(path.stat().st_size for path in checkpoint.rglob('*') if path.is_file())
print(json.dumps({'available': sample['ram_available_bytes'], 'load_reasons': resources.predictive_load(sample, size), 'step_reasons': resources.predictive_step(sample), 'checkpoint_bytes': size, 'paging': sample['pages_input_per_sec'], 'gpu_used': sample['gpu_used_mib']}, indent=2))
