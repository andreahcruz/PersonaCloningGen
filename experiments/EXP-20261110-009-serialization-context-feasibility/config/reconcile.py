"""CPU-only reconciliation of completed EXP009; never invokes a GPU worker."""
import hashlib
import json
import math
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

out = ROOT/'raw/reconciliation'
assert not out.exists(), 'preserve previous reconciliation; use a new report version'
out.mkdir()
shutil.copy2(ROOT/'manifest.yaml', out/'manifest.before.yaml')
shutil.copy2(ROOT/'notes.md', out/'notes.before.md')
# Hash all pre-existing results/checkpoints/configs before adding any report.
existing = {str(p.relative_to(ROOT)): sha(p) for p in ROOT.rglob('*')
            if p.is_file() and out not in p.parents and p.name not in ('manifest.yaml', 'notes.md')}
dump(out/'existing_artifact_hashes.json', existing)
protected = read(ROOT/'raw/protected.json')
assert all(sha(REPO/p) == value for p, value in protected.items())
rows, evidence = [], []
for label in ['512', '512_profile', '2048', '4096', '8192', '16384']:
    v = read(ROOT/f'metrics/{label}.json')
    assert v['status'] == 'PASS' and v['returncode'] == 0 and not v['monitor_stop']
    assert v['optimizer_steps'] == 3 and len(v['microstep_losses']) == 48
    assert all(math.isfinite(x) for x in v['microstep_losses'])
    assert len(v['gradients']) == 3 and all(g['finite'] and g['nonzero'] for g in v['gradients'])
    assert v['parameter_changed'] and v['backward_recomputation_verified']
    assert v['saved_args_verified'] == 'PASS' and v['backend_flags_restored']
    assert v['backend_flags_active'] == dict(flash=False, efficient=False, math=False, cudnn=True)
    assert v['validation_loss'] == v['reloaded_validation_loss'] and math.isfinite(v['validation_loss'])
    assert len(v['checkpoint_flags']) == 33 and all(v['checkpoint_flags'].values())
    for events in v['layer_forward_events'].values():
        assert [e['grad_enabled'] for e in events if e['training']] == [False, True]*48
    samples = read(ROOT/f'raw/{label}_resources.json')
    assert samples and v['elapsed_seconds'] < 1800
    for s in samples:
        assert s['ram_available_bytes'] >= 4*1024**3
        assert s['gpu_total_mib']-s['gpu_used_mib'] >= 1536
        assert s['commit_used_bytes'] < .9*s['commit_limit_bytes']
        assert s['disk_free_bytes'] >= 4*1024**3
    args = read(ROOT/f'raw/{label}_worker_training_args.json')
    assert args['status'] == 'PASS' and args['weights_only'] and args['fields_compared'] == 132
    assert args['config']['max_length'] == v['limit']
    dest = ROOT/('profiling/512/attempt1/adapter' if label == '512_profile' else f'stages/{label}/adapter')
    assert sha(dest/'adapter_model.safetensors') == v['adapter_sha256']
    assert (dest/'checkpoint-3/training_args.bin').is_file()
    saved = read(dest/'checkpoint-3/training_args.json')
    assert saved['status'] == 'PASS' and saved['weights_only']
    for b in v['device_checks'].values():
        assert b['device'] == 'cuda:0' and b['BOS_positions'] == [0]
    warm = v['steps'][1:]
    row = dict(configured_context=v['limit'], actual_train_tokens=v['mask_checks'][0]['tokens'],
               supervised_tokens=v['mask_checks'][0]['supervised'],
               actual_validation_tokens=v['device_checks']['validation']['length'], status='PASS',
               peak_allocated_gib=max([s['allocated_peak'] for s in v['steps']]+[v['peak_allocated_final']])/2**30,
               peak_reserved_gib=max([s['reserved_peak'] for s in v['steps']]+[v['peak_reserved_final']])/2**30,
               peak_sampled_device_gib=v['observed_resources']['max_gpu_used_mib']/1024,
               min_available_ram_gib=v['observed_resources']['min_ram_available_bytes']/2**30,
               min_gpu_headroom_gib=v['observed_resources']['min_gpu_headroom_mib']/1024,
               warm_step_seconds=statistics.mean(s['seconds'] for s in warm),
               warm_supervised_tokens_per_second=16*v['mask_checks'][0]['supervised']*len(warm)/sum(s['seconds'] for s in warm),
               cold_step_seconds=v['steps'][0]['seconds'], elapsed_seconds=v['elapsed_seconds'],
               recomputation='48 forward/recompute pairs at each sampled layer0/31',
               validation_loss=v['validation_loss'], reload_loss=v['reloaded_validation_loss'],
               checkpoint_save_reload='PASS', samples_checked=len(samples),
               max_sample_gap_seconds=max(b['time']-a['time'] for a,b in zip(samples,samples[1:])),
               max_commit_ratio=max(s['commit_used_bytes']/s['commit_limit_bytes'] for s in samples))
    evidence.append(dict(stage=label, checks='PASS', result_sha256=sha(ROOT/f'metrics/{label}.json')))
    if label != '512_profile': rows.append(row)
profile = read(ROOT/'raw/512_profile_profile_operators.json')
assert any('_scaled_dot_product_cudnn_attention' in s for s in profile)
assert any('_cudnn_attention_backward' in s for s in profile)
assert not any('_attention_math' in s for s in profile)
longest = read(ROOT/'config/longest_written.json')
raw16 = json.loads((ROOT/'config/16384/dataset.jsonl').read_text(encoding='utf-8').splitlines()[0])
assert longest['split'] == 'train' and longest['tokens'] == rows[-1]['actual_train_tokens'] == 13494
assert raw16 == longest['row']
audit = read(REPO/'experiments/EXP-20261108-011-corpus-length-audit/metrics/lengths.json')
written = audit['comparisons']['without_youtube']
assert written['chat']['max'] == 13494 and written['chat']['n'] == 24235
report = dict(schema='EXP009-reconciled.v1', reconciled_at=datetime.now(timezone.utc).isoformat(),
              status='PASS bounded feasibility', longest_actual_training_sequence=13494,
              configured_max_context=16384, full_16384_token_stress_test=False,
              rows=rows, checks=evidence, historical_files_unchanged=len(protected),
              written_document_length_coverage=dict(fitting=24235,total=24235,excluded=0,
                  basis='prior registered audit and maximum real eligible training example; eligibility is not authorship certification'),
              gpu_work_launched_during_reconciliation=False,
              limitations=['Three updates per stage; no long-run reliability or writing-quality claim.',
                           '8K stage actual7305;16K stage actual13494; no synthetic exact-capacity test.',
                           'Longer-stage validation1552 tokens; no full-length validation stress.',
                           'Peak total VRAM sampled, not instantaneous; offload transfers unquantified.'])
dump(ROOT/'metrics/reconciled_report.json', report)
assert all(sha(ROOT/p) == h for p,h in existing.items())
dump(out/'integrity_verification.json', dict(existing_experiment_files_unchanged=len(existing),
     historical_files_unchanged=len(protected), all_checks_passed=True))
print(json.dumps(report, indent=2))
