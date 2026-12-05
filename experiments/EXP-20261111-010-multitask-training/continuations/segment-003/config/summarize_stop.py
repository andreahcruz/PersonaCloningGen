import hashlib
import json
from pathlib import Path

root = Path(r'experiments/EXP-20261111-010-multitask-training/continuations/segment-003')
rows = [json.loads(line) for line in (root / 'raw/resource_monitor.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
progress = json.loads((root / 'metrics/progress.json').read_text(encoding='utf-8'))
status = json.loads((root / 'raw/launch_status.json').read_text(encoding='utf-8'))

def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

checkpoint50 = Path(r'experiments/EXP-20261111-010-multitask-training/adapter/checkpoint-50/adapter_model.safetensors')
checkpoint100 = root / 'adapter/checkpoint-100/adapter_model.safetensors'
best = root / 'best_checkpoint/adapter_model.safetensors'
summary = {
    'samples': len(rows),
    'elapsed_seconds': rows[-1]['elapsed_seconds'],
    'available_before': rows[0]['ram_available_bytes'],
    'minimum_available_ram': min(row['ram_available_bytes'] for row in rows),
    'peak_host_consumption': max(row['ram_total_bytes'] - row['ram_available_bytes'] for row in rows),
    'peak_commit_used': max(row['commit_used_bytes'] for row in rows),
    'commit_limit': rows[-1]['commit_limit_bytes'],
    'minimum_gpu_headroom_mib': min(row['gpu_total_mib'] - row['gpu_used_mib'] for row in rows),
    'peak_gpu_used_mib': max(row['gpu_used_mib'] for row in rows),
    'peak_pages': max(row['pages_input_per_sec'] or 0 for row in rows),
    'minimum_disk_free': min(row['disk_free_bytes'] for row in rows),
    'checkpoint50_sha': sha(checkpoint50),
    'checkpoint100_sha': sha(checkpoint100),
    'best_sha': sha(best),
    'best_matches_100': sha(best) == sha(checkpoint100),
    'global_step': progress['global_step'],
    'cursor': progress['cursor'],
    'segment_steps': progress['steps_completed'],
    'last_step_seconds': progress['last']['seconds'],
    'last_tokens_per_second': progress['last']['tokens_per_second'],
    'evaluations': progress['evaluations'],
    'stop_reason': status['stop_reason'],
    'returncode': status['returncode'],
}
(root / 'metrics/stop_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
print(json.dumps(summary, indent=2))
