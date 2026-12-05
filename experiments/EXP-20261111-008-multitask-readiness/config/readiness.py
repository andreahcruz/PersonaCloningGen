"""CPU readiness after EXP-007. Reads that candidate; does not rebuild or edit it.

No model weights are loaded.
"""
import collections, ctypes, hashlib, json, shutil, subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
OLD = REPO / 'experiments/EXP-20261111-007-multitask-preparation-repair'
LONG = 2048
RAM_GATE = 16 * 1024 ** 3
ALLOWED = {'ordinary_source_record', 'confirmed_target_author', 'target_author_mentions_other'}
PILOT = REPO / 'experiments/EXP-20261110-010-full-document-pilot/adapter/checkpoint-24'
FP32 = REPO / 'experiments/EXP-20261110-009-serialization-context-feasibility/stages/512/adapter/checkpoint-3'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def directory_files(root):
    rows = []
    for path in sorted(root.rglob('*')):
        if path.is_file():
            rows.append({'path': str(path.relative_to(root)).replace('\\', '/'), 'bytes': path.stat().st_size})
    return {'root': str(root.relative_to(REPO)).replace('\\', '/'), 'files': rows, 'bytes': sum(row['bytes'] for row in rows)}


def resources():
    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(name, ctypes.c_ulonglong) for name in ['total_phys', 'avail_phys', 'total_page', 'avail_page', 'total_virtual', 'avail_virtual', 'extended']]
    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError('GlobalMemoryStatusEx failed')
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'], text=True).strip()
    return {'ram_available_bytes': status.avail_phys, 'ram_total_bytes': status.total_phys, 'disk_free_bytes': shutil.disk_usage(REPO).free, 'gpu_query': gpu, 'model_loaded': False}


def loss_probe():
    import math
    import torch
    from transformers.loss.loss_utils import ForCausalLMLoss
    vocab = 17

    def pack(values):
        labels = torch.zeros(len(values), dtype=torch.long)
        logits = torch.full((len(values), vocab), -80.0)
        logits[:, 0] = 0.0
        logits[:, 1] = torch.tensor([math.log(math.exp(float(value)) - 1.0) for value in values])
        return logits, labels

    short_logits, short_labels = pack([1.0])
    long_logits, long_labels = pack([4.0, 4.0, 4.0, 4.0])
    items = torch.tensor(5.0)
    accumulated = ForCausalLMLoss(short_logits, None, vocab, items, shift_labels=short_labels) + ForCausalLMLoss(long_logits, None, vocab, items, shift_labels=long_labels)
    token_mean = (torch.nn.functional.cross_entropy(short_logits, short_labels, reduction='sum') + torch.nn.functional.cross_entropy(long_logits, long_labels, reduction='sum')) / 5
    example_mean = (torch.nn.functional.cross_entropy(short_logits, short_labels, reduction='mean') + torch.nn.functional.cross_entropy(long_logits, long_labels, reduction='mean')) / 2
    return {'matches_token_weighted_mean': bool(torch.isclose(accumulated, token_mean, rtol=1e-5, atol=1e-5)),
            'matches_example_weighted_mean': bool(torch.isclose(accumulated, example_mean, rtol=1e-4, atol=1e-4)),
            'model_loaded': False}


def main():
    assert not (R / 'metrics/readiness.json').exists(), 'preserve completed readiness run'
    (R / 'metrics').mkdir(exist_ok=True)
    (R / 'raw').mkdir(exist_ok=True)
    before = {name: sha(OLD / name) for name in ['manifest.yaml', 'final_report.md', 'metrics/preparation.json', 'metrics/gates.json', 'config/admitted_documents.jsonl', 'config/admitted_task_pool.jsonl', 'config/proposed_exposure_plan.jsonl', 'config/validation_proposal.jsonl']}
    dump(R / 'raw/exp007_preservation.json', before)
    import yaml
    manifest = yaml.safe_load((OLD / 'manifest.yaml').read_text(encoding='utf-8'))
    admitted = read_jsonl(OLD / 'config/admitted_documents.jsonl')
    rows = read_jsonl(OLD / 'config/admitted_task_pool.jsonl')
    ledger = read_jsonl(OLD / 'raw/document_ledger.jsonl')
    review = read_jsonl(OLD / 'config/review_documents.jsonl')
    plan = read_jsonl(OLD / 'config/proposed_exposure_plan.jsonl')
    proposal = read_jsonl(OLD / 'config/validation_proposal.jsonl')
    duplicates = json.loads((OLD / 'raw/duplicate_matches.json').read_text(encoding='utf-8'))
    admitted_ids = {doc['id'] for doc in admitted}
    families = collections.defaultdict(set)
    for doc in admitted:
        families[doc['group_id']].add(doc['split'])
    cross_families = [group for group, splits in families.items() if len(splits) > 1]
    leaked_duplicates = sorted(set(duplicates) & admitted_ids)
    authorship_leaks = [doc['id'] for doc in admitted if doc['authorship'] not in ALLOWED]
    uncertain = [doc for doc in ledger if doc['authorship'] == 'uncertain']
    uncertain_admitted = [doc['id'] for doc in uncertain if doc['id'] in admitted_ids]
    docs = {doc['id']: doc for doc in admitted}
    span_errors = []
    for row in rows:
        doc = docs[row['source_document_id']]
        start, end = row['span']
        if row['output'] != doc['body'][start:end] or row['split'] != 'train' or doc['split'] != 'train' or row['group_id'] != doc['group_id']:
            span_errors.append(row['id'])
            if len(span_errors) >= 5:
                break
    visits = collections.Counter(item['pool'] for item in plan)
    validation_ids = {doc['id'] for doc in admitted if doc['split'] == 'validation'}
    proposal_errors = [item['id'] for item in proposal if item['id'] not in validation_ids or item['split'] != 'validation']
    lengths = {split: [doc['tokens'] for doc in admitted if doc['split'] == split] for split in ['train', 'validation', 'test']}
    # Held-out length search uses existing ownership only. Exclusions stay excluded.
    blog_lines = (REPO / 'data/cleaned/jasonlemkin_blog.jsonl').read_text(encoding='utf-8').splitlines()
    pins = json.loads((OLD / 'config/pins.json').read_text(encoding='utf-8'))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(pins['tokenizer_path'], local_files_only=True)
    tokenizer.model_max_length = 10 ** 9
    heldout = []
    scanned = 0
    for doc in ledger:
        if doc['source'] != 'blog' or doc['split'] != 'validation' or doc['disposition'] == 'admitted':
            continue
        scanned += 1
        body = json.loads(blog_lines[doc['source_line'] - 1]).get('content') or ''
        tokens = len(tokenizer(body, add_special_tokens=False)['input_ids'])
        if tokens <= LONG:
            continue
        heldout.append({'id': doc['id'], 'group_id': doc['group_id'], 'tokens': tokens, 'authorship': doc['authorship'], 'reasons': doc.get('reasons', []), 'eligible_without_reopening_gates': False})
    heldout.sort(key=lambda item: -item['tokens'])
    usable = [item for item in heldout if item['authorship'] in ALLOWED and not item['reasons'] and item['tokens'] > LONG and item['group_id'] not in {doc['group_id'] for doc in admitted if doc['split'] != 'validation'}]
    long_report = {'threshold_chat_tokens': LONG, 'admitted_validation_max': max(lengths['validation']), 'admitted_validation_over_threshold': sum(tokens > LONG for tokens in lengths['validation']),
                   'admitted_test_max': max(lengths['test']), 'admitted_train_over_threshold': sum(tokens > LONG for tokens in lengths['train']),
                   'excluded_validation_blogs_scanned': scanned, 'excluded_validation_blogs_over_threshold': len(heldout), 'usable_without_changing_gates_or_splits': len(usable),
                   'reason_counts': dict(collections.Counter(item['reasons'][0] if item['reasons'] else 'none' for item in heldout if item['tokens'] > LONG)),
                   'longest_excluded': heldout[:12],
                   'limitation': None if usable else 'No validation-owned blog above 2048 tokens is both attributable and free of an existing exclusion. Unresolved, train-owned, and test-owned long documents were not reassigned. The 54 uncertain records stay out. An independent long validation set cannot be established from the frozen splits.'}
    pilot = directory_files(PILOT)
    fp32 = directory_files(FP32)
    host = resources()
    full = max(pilot['bytes'], fp32['bytes'])
    copies = {'recovery': 3, 'best': 1, 'temporary_write_before_rotation': 1}
    peak_copies = sum(copies.values())
    logs_allowance = 100 * 1024 ** 2
    peak_bytes = peak_copies * full + logs_allowance
    storage = {'measured_bf16_full_checkpoint': pilot, 'measured_fp32_full_checkpoint': fp32,
               'budget_uses': 'larger measured full checkpoint directory, including adapter, optimizer, scheduler, RNG, trainer state, tokenizer, and args',
               'adapter_only_bytes': next(row['bytes'] for row in pilot['files'] if row['path'] == 'adapter_model.safetensors'),
               'optimizer_bytes': next(row['bytes'] for row in pilot['files'] if row['path'] == 'optimizer.pt'),
               'scheduler_bytes': next(row['bytes'] for row in pilot['files'] if row['path'] == 'scheduler.pt'),
               'copies': copies, 'peak_copies': peak_copies, 'log_and_manifest_allowance_bytes': logs_allowance, 'peak_bytes': peak_bytes,
               'disk_free_bytes': host['disk_free_bytes'], 'margin_bytes': host['disk_free_bytes'] - peak_bytes, 'fits': host['disk_free_bytes'] > peak_bytes * 2,
               'note': 'Installed Trainer._save_checkpoint writes the full directory, then rotate_checkpoints deletes older recovery directories. The separate best copy is budgeted on top. Adapter file size is not the resumable checkpoint.'}
    loss = loss_probe()
    proposed = json.loads((OLD / 'config/proposed_model.json').read_text(encoding='utf-8'))
    config_ok = proposed['microbatch'] == 1 and proposed['gradient_accumulation'] == 16 and proposed['steps_max'] == 250 and proposed['sampling_seed'] == 298 and proposed['training_seed'] == 42 and proposed['max_sequence_tokens'] == 16384
    dataset_hash = sha(OLD / 'config/admitted_task_pool.jsonl')
    sampling_hash = sha(OLD / 'config/proposed_exposure_plan.jsonl')
    shortfall = max(0, RAM_GATE - host['ram_available_bytes'])
    correctness = []
    if cross_families or leaked_duplicates or authorship_leaks or uncertain_admitted or span_errors or proposal_errors:
        correctness.append('split_authorship_or_span')
    if not loss['matches_token_weighted_mean'] or loss['matches_example_weighted_mean']:
        correctness.append('loss_normalization')
    if dataset_hash != manifest['data']['processed_dataset_hash']:
        correctness.append('dataset_hash')
    if not config_ok:
        correctness.append('frozen_config')
    if not storage['fits']:
        correctness.append('checkpoint_storage')
    if shortfall:
        correctness.append('startup_ram')
    report = {'status': 'FAIL' if correctness else 'PASS', 'training_started': False, 'model_loaded': False,
              'correctness_blockers': correctness, 'only_blocker_is_host_ram': correctness == ['startup_ram'],
              'limitations_not_correctness_blockers': ['no_independent_long_validation_set', '54_uncertain_records_remain_excluded_by_choice'],
              'optional_improvements': ['Manual review could recover some of the 54 uncertain records. It is not required for training.', 'A future separately approved long-document collection could add held-out length coverage.'],
              'ram': {'available_bytes': host['ram_available_bytes'], 'gate_bytes': RAM_GATE, 'shortfall_bytes': shortfall, 'shortfall_gib': shortfall / 1024 ** 3},
              'checks': {'family_cross_splits': len(cross_families), 'admitted_cross_split_duplicate_ids': len(leaked_duplicates), 'authorship_leaks': len(authorship_leaks), 'uncertain_records': len(uncertain), 'uncertain_admitted': len(uncertain_admitted), 'review_documents': len(review), 'span_errors': len(span_errors), 'task_rows': len(rows), 'plan_visits': dict(visits), 'proposal_errors': len(proposal_errors), 'dataset_hash_matches_manifest': dataset_hash == manifest['data']['processed_dataset_hash'], 'sampling_plan_sha256': sampling_hash, 'loss': loss, 'config_ok': config_ok}}
    assert {name: sha(OLD / name) for name in before} == before, 'EXP-007 changed'
    dump(R / 'metrics/long_validation.json', long_report)
    dump(R / 'metrics/storage.json', storage)
    dump(R / 'raw/resource_snapshot.json', host)
    dump(R / 'metrics/readiness.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
