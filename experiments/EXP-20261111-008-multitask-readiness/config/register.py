"""Write this run's manifest. Does not load model weights or edit EXP-007."""
import json, platform, subprocess
from datetime import datetime, timezone
from pathlib import Path
import yaml

R = Path(__file__).resolve().parents[1]
OLD = R.parents[1] / 'experiments/EXP-20261111-007-multitask-preparation-repair'
assert not (R / 'manifest.yaml').exists(), 'preserve registered manifest'
previous = yaml.safe_load((OLD / 'manifest.yaml').read_text(encoding='utf-8'))
pins = json.loads((OLD / 'config/pins.json').read_text(encoding='utf-8'))
packages = subprocess.check_output([str(R.parents[1] / 'host_finetune/.venv/Scripts/python.exe'), '-m', 'pip', 'freeze'], text=True)
(R / 'config/packages.txt').write_text(packages, encoding='utf-8')
gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], text=True).strip()
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=R.parents[1]).strip()
manifest = {
    'experiment_id': R.name,
    'timestamp': datetime.now(timezone.utc).isoformat(),
    'status': 'readiness_fail_host_ram_only',
    'git': {'commit': commit, 'dirty': True, 'branch': 'codex/ft-mtask-01'},
    'execution_commands': [
        'CUDA_VISIBLE_DEVICES=-1 host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261111-008-multitask-readiness/config/readiness.py',
        'CUDA_VISIBLE_DEVICES=-1 host_finetune/.venv/Scripts/python.exe -B -m unittest experiments.EXP-20261111-008-multitask-readiness.config.test_readiness',
        'host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261111-008-multitask-readiness/config/register.py',
    ],
    'data': {
        'source_manifest': 'experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl',
        'source_hashes': previous['data']['source_hashes'],
        'processed_dataset_hash': previous['data']['processed_dataset_hash'],
        'split_manifest_hash': previous['data']['split_manifest_hash'],
        'gold_eval_hash': previous['data']['gold_eval_hash'],
    },
    'rag': {key: 'n/a: retrieval off' for key in ['persona_profile_hash', 'chroma_collection', 'index_version_or_snapshot', 'embedding_model']},
    'model': {
        'model_name': pins['model_repo'],
        'model_or_adapter_hash': pins['files'],
        'config': 'EXP-007 config/proposed_model.json held fixed; model weights not loaded or rehashed',
        'random_seed': {'training': 42, 'sampling': 298},
    },
    'evaluation': {'evaluator_commit': commit, 'judge_model': 'n/a: no judge execution', 'judge_config': 'n/a: no judge execution'},
    'environment': {'python_version': platform.python_version(), 'package_snapshot': 'config/packages.txt', 'hardware': {'gpu': gpu, 'platform': platform.platform()}},
    'outputs': {'raw': 'raw/', 'metrics': 'metrics/', 'warnings_and_failures': 'metrics/readiness.json; final_report.md'},
}
(R / 'manifest.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding='utf-8')
print('manifest written')
