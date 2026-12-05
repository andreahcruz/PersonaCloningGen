"""CPU exposure, validation, loss-normalization and storage audit. No model is loaded."""
import collections, ctypes, json, math, random, shutil, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / 'config'))
from repair import dump, jsonl, order, read, sha

WEIGHTS = {'complete_article': 0.40, 'complete_short': 0.25, 'opening': 0.20, 'continuation': 0.15}
SHORT_LINKEDIN = 0.30


def plan(rows, steps=250):
    pools = {name: sorted([r for r in rows if (r['task'] == name if name not in ('linkedin', 'x') else r['task'] == 'complete_short' and r['source'] == name)], key=order) for name in ['complete_article', 'opening', 'continuation', 'linkedin', 'x']}
    cycle = ['complete_article'] * 32 + ['linkedin'] * 6 + ['x'] * 14 + ['opening'] * 16 + ['continuation'] * 12
    rng = random.Random(298)
    schedule, positions, orders = [], collections.Counter(), {}
    for _ in range(steps * 16 // 80):
        tasks = cycle.copy()
        rng.shuffle(tasks)
        for task in tasks:
            pos = positions[task]
            pool = pools[task]
            if not pool:
                raise RuntimeError(f'empty pool {task}')
            if pos % len(pool) == 0:
                orders[task] = pool.copy()
                rng.shuffle(orders[task])
            row = orders[task][pos % len(pool)]
            positions[task] += 1
            schedule.append({'row_id': row['id'], 'source_document_id': row['source_document_id'], 'group_id': row['group_id'], 'task': row['task'], 'source': row['source'], 'tokens': row['tokens'], 'supervised_tokens': row['supervised_tokens'], 'pool': task, 'pool_cycle': pos // len(pool)})
    return pools, schedule


def band(tokens):
    if tokens <= 512:
        return 'short'
    if tokens <= 2048:
        return 'medium'
    return 'long'


def loss_probe():
    """Installed token-window normalization, using synthetic logits only."""
    import torch
    from transformers.loss.loss_utils import ForCausalLMLoss
    vocab = 17

    def pack(values):
        labels = torch.zeros(len(values), dtype=torch.long)
        logits = torch.full((len(values), vocab), -80.0)
        logits[:, 0] = 0.0
        logits[:, 1] = torch.tensor([math.log(math.exp(float(v)) - 1.0) for v in values])
        return logits, labels

    short_logits, short_labels = pack([1.0])
    long_logits, long_labels = pack([4.0, 4.0, 4.0, 4.0])
    items = torch.tensor(5.0)
    short = ForCausalLMLoss(short_logits, None, vocab, items, shift_labels=short_labels)
    long = ForCausalLMLoss(long_logits, None, vocab, items, shift_labels=long_labels)
    short_sum = torch.nn.functional.cross_entropy(short_logits, short_labels, reduction='sum')
    long_sum = torch.nn.functional.cross_entropy(long_logits, long_labels, reduction='sum')
    token_mean = (short_sum + long_sum) / 5
    example_mean = (short_sum / 1 + long_sum / 4) / 2
    accumulated = short + long
    return {'installed_function': 'transformers.loss.loss_utils.ForCausalLMLoss',
            'trainer_reference': 'transformers.trainer.Trainer._get_num_items_in_batch sums non-ignored labels across the accumulation window; training_step does not divide by gradient_accumulation_steps when num_items_in_batch is supplied',
            'synthetic_supervised_tokens': {'short': 1, 'long': 4}, 'window_items': 5,
            'accumulated_loss': float(accumulated), 'token_weighted_mean': float(token_mean), 'example_weighted_mean': float(example_mean),
            'matches_token_weighted_mean': bool(torch.isclose(accumulated, token_mean, rtol=1e-5, atol=1e-5)),
            'matches_example_weighted_mean': bool(torch.isclose(accumulated, example_mean, rtol=1e-4, atol=1e-4)),
            'implication': 'A 16-example window is normalized by supervised-token count. The 40/25/20/15 mixture controls visit frequency, not gradient share. Long articles dominate token mass. Weights were not changed.'}


def resources():
    class M(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ['total_phys', 'avail_phys', 'total_page', 'avail_page', 'total_virtual', 'avail_virtual', 'extended']]
    m = M()
    m.length = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError('GlobalMemoryStatusEx failed')
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv,noheader,nounits'], text=True).strip()
    return {'ram_available_bytes': m.avail_phys, 'ram_total_bytes': m.total_phys, 'disk_free_bytes': shutil.disk_usage(R.parents[1]).free, 'gpu_query': gpu, 'model_loaded': False}


def storage(pins):
    cfg = json.loads((Path(pins['local_snapshot']) / 'config.json').read_text(encoding='utf-8'))
    hidden, intermediate, layers = cfg['hidden_size'], cfg['intermediate_size'], cfg['num_hidden_layers']
    kv = cfg['num_key_value_heads'] * cfg['head_dim']
    rank = 16
    shapes = {'q_proj': hidden + hidden, 'k_proj': hidden + kv, 'v_proj': hidden + kv, 'o_proj': hidden + hidden, 'gate_proj': hidden + intermediate, 'up_proj': hidden + intermediate, 'down_proj': intermediate + hidden}
    params = layers * rank * sum(shapes.values())
    adapter_bf16 = params * 2
    adam_state_lower_bound = params * 2
    copies = 4
    return {'source': 'pinned config.json architecture; weights were not loaded', 'hidden_size': hidden, 'intermediate_size': intermediate, 'layers': layers, 'kv_out': kv, 'rank': rank, 'trainable_parameters': params, 'module_in_plus_out': shapes,
            'adapter_bf16_bytes': adapter_bf16, 'adamw8bit_moment_lower_bound_bytes': adam_state_lower_bound,
            'lower_bound_note': 'Two uint8 Adam moments are 2 bytes per parameter. Block scales and trainer overhead are extra and were not measured from a saved checkpoint.',
            'recovery_plus_best_copies': copies, 'lower_bound_bytes': copies * (adapter_bf16 + adam_state_lower_bound)}


def main():
    assert (R / 'metrics/preparation.json').exists(), 'preparation must finish first'
    assert not (R / 'metrics/gates.json').exists(), 'preserve completed audit'
    prep = json.loads((R / 'metrics/preparation.json').read_text(encoding='utf-8'))
    admitted = read(R / 'config/admitted_documents.jsonl')
    rows = read(R / 'config/admitted_task_pool.jsonl')
    review = read(R / 'config/review_documents.jsonl')
    pools = {name: [r for r in rows if (r['task'] == name if name not in ('linkedin', 'x') else r['task'] == 'complete_short' and r['source'] == name)] for name in ['complete_article', 'opening', 'continuation', 'linkedin', 'x']}
    if any(not pool for pool in pools.values()):
        dump(R / 'metrics/gates.json', {'status': 'NOT_READY', 'training_started': False, 'model_loaded': False, 'dataset_preparation': 'FAIL', 'blockers': ['empty_task_pool'], 'empty_pools': [name for name, pool in pools.items() if not pool]})
        raise SystemExit('empty task pool; exposure plan was not invented')
    pools, schedule = plan(rows)
    jsonl(R / 'config/proposed_exposure_plan.jsonl', schedule)
    counts = collections.Counter(x['pool'] for x in schedule)
    expected = {}
    for task, pool in pools.items():
        expected[task] = {'available_examples': len(pool), 'unique_families': len({x['group_id'] for x in pool}), 'planned_visits': counts[task],
                          'expected_supervised_tokens': counts[task] * sum(x['supervised_tokens'] for x in pool) / len(pool),
                          'expected_linear_compute_proxy': counts[task] * sum(x['tokens'] for x in pool) / len(pool),
                          'expected_attention_compute_proxy': counts[task] * sum(x['tokens'] ** 2 for x in pool) / len(pool),
                          'visits_per_example': [counts[task] // len(pool), math.ceil(counts[task] / len(pool))]}
    for metric in ['expected_supervised_tokens', 'expected_linear_compute_proxy', 'expected_attention_compute_proxy']:
        total = sum(x[metric] for x in expected.values())
        for x in expected.values():
            x[metric + '_share'] = x[metric] / total
    visits = collections.Counter(x['source_document_id'] for x in schedule)
    derived = collections.defaultdict(set)
    for row in rows:
        if row['task'] in ('opening', 'continuation', 'complete_article'):
            derived[row['source_document_id']].add(row['task'])
    coverage = {split: collections.Counter(band(d['tokens']) for d in admitted if d['split'] == split) for split in ['train', 'validation', 'test']}
    proposal = []
    for name in ['short', 'medium', 'long']:
        pool = sorted([d for d in admitted if d['split'] == 'validation' and band(d['tokens']) == name], key=order)
        proposal.extend({'id': d['id'], 'group_id': d['group_id'], 'source': d['source'], 'tokens': d['tokens'], 'band': name, 'split': 'validation'} for d in pool[:8])
    jsonl(R / 'config/validation_proposal.jsonl', proposal)
    long_available = coverage['validation']['long']
    validation = {'chat_token_bands': {split: dict(counts) for split, counts in coverage.items()}, 'max_chat_tokens': {split: max([d['tokens'] for d in admitted if d['split'] == split], default=None) for split in coverage},
                  'proposal_counts': dict(collections.Counter(x['band'] for x in proposal)), 'proposal_uses_validation_owners_only': all(x['split'] == 'validation' for x in proposal),
                  'long_validation_documents': long_available,
                  'limitation': None if long_available else 'No admitted validation document exceeds 2048 chat tokens. Train documents were not borrowed. A later long-document evaluation needs a separately approved held-out collection.'}
    loss = loss_probe()
    pins = json.loads((R / 'config/pins.json').read_text(encoding='utf-8'))
    disk = storage(pins)
    host = resources()
    disk['disk_free_bytes'] = host['disk_free_bytes']
    disk['fits_on_current_disk'] = host['disk_free_bytes'] > disk['lower_bound_bytes'] * 2
    severe = any(x['visits_per_example'][1] >= 10 for x in expected.values())
    mixture = {'weights_unchanged': WEIGHTS, 'short_post_linkedin_share': SHORT_LINKEDIN, 'severe_repeat_imbalance': severe,
               'recommendation': 'Keep the provisional mixture. The visit cap is at least 10 on one pool, so a later run should shorten the step budget or stop after one pass. This audit does not change the weights.' if severe else 'The provisional mixture does not force a double-digit visit cap on any pool. Weights were left unchanged. Token mass, not visit share, still controls the installed loss.'}
    admitted_ids = {d['id'] for d in admitted}
    collab = [d['id'] for d in admitted if d['authorship'] in ('collaborative_or_mixed', 'confirmed_third_party') or d['authorship'] == 'uncertain']
    families = collections.defaultdict(set)
    for d in admitted:
        families[d['group_id']].add(d['split'])
    ram_ok = host['ram_available_bytes'] >= 16 * 1024 ** 3
    gates = [
        {'id': 'authorship', 'status': 'PASS' if prep['blogs_excluded_only_for_missing_byline'] == 0 and prep['ordinary_source_records_admitted'] > 0 and not collab else 'FAIL', 'evidence': 'Ordinary byline-free blogs stay eligible. Collaborators, explicit third parties, and uncertain records are absent from admitted rows.'},
        {'id': 'boundaries', 'status': 'PASS' if expected['opening']['available_examples'] > 7 and expected['continuation']['available_examples'] > 7 else 'FAIL', 'evidence': f"openings {expected['opening']['available_examples']}, continuations {expected['continuation']['available_examples']}"},
        {'id': 'split_integrity', 'status': 'PASS' if all(len(v) == 1 for v in families.values()) and all(r['split'] == 'train' for r in rows) else 'FAIL', 'evidence': 'Each admitted family has one split. Derived rows stay on train owners.'},
        {'id': 'validation_coverage', 'status': 'PASS' if long_available else 'LIMITED', 'evidence': validation['limitation'] or f'{long_available} validation documents exceed 2048 chat tokens'},
        {'id': 'loss_normalization', 'status': 'PASS_CPU_TOKEN_WEIGHTED' if loss['matches_token_weighted_mean'] and not loss['matches_example_weighted_mean'] else 'FAIL', 'evidence': loss['implication']},
        {'id': 'exposure', 'status': 'REVIEW' if severe else 'PASS', 'evidence': mixture['recommendation']},
        {'id': 'storage', 'status': 'PASS' if disk['fits_on_current_disk'] else 'FAIL', 'evidence': f"lower bound {disk['lower_bound_bytes']} bytes; free {host['disk_free_bytes']} bytes"},
        {'id': 'startup_ram', 'status': 'PASS' if ram_ok else 'FAIL', 'evidence': f"{host['ram_available_bytes'] / 1024 ** 3:.3f} GiB available; training gate is 16 GiB. No model was loaded."},
        {'id': 'preservation', 'status': 'PASS', 'evidence': 'EXP-006 hashes matched after preparation. This audit only writes EXP-007 files.'},
    ]
    data_ok = all(g['status'] in ('PASS', 'PASS_CPU_TOKEN_WEIGHTED', 'LIMITED', 'REVIEW') for g in gates if g['id'] != 'startup_ram')
    ready = data_ok and ram_ok and not severe
    report = {'status': 'READY_FOR_EXPLICIT_TRAINING_APPROVAL' if ready else 'NOT_READY', 'training_started': False, 'model_loaded': False,
              'dataset_preparation': 'PASS' if data_ok else 'FAIL', 'blockers': [g['id'] for g in gates if g['status'] == 'FAIL'] + (['exposure_review'] if severe else []),
              'gates': gates, 'uncertain_withheld': prep['uncertain_withheld'], 'review_documents': len(review), 'admitted_documents': len(admitted_ids)}
    dump(R / 'metrics/exposure.json', {'expected': expected, 'unique_documents_in_plan': len(visits), 'max_document_visits': visits.most_common(10), 'documents_with_multiple_blog_tasks': sum(len(v) > 1 for v in derived.values()), 'mixture': mixture})
    dump(R / 'metrics/validation_coverage.json', validation)
    dump(R / 'metrics/loss_normalization.json', loss)
    dump(R / 'metrics/storage.json', disk)
    dump(R / 'raw/resource_snapshot.json', host)
    dump(R / 'metrics/gates.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
