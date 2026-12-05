"""Checkpoint save that keeps retention separate from serialized training arguments."""
import json
import shutil
import time
from pathlib import Path


IDENTITY_FIELDS = (
    'learning_rate',
    'scheduler_horizon',
    'sampler_cursor',
    'adapter_config_sha256',
    'gradient_accumulation_steps',
    'eval_steps',
    'save_steps',
    'bf16',
    'fp16',
    'loss_normalization',
    'dataset_sha256',
)


def reject_identity_change(expected, actual):
    mismatches = {}
    for key in IDENTITY_FIELDS:
        if key not in expected or key not in actual:
            mismatches[key] = (expected.get(key), actual.get(key))
        elif expected[key] != actual[key]:
            mismatches[key] = (expected[key], actual[key])
    if mismatches:
        raise AssertionError(('scientific identity changed', mismatches))
    return True


def save_without_mutating_args(args, write, persistent_limit):
    """Call Trainer save while save_total_limit stays at its persistent value.

    Rotation is suppressed on the Trainer function Trainer._save_checkpoint
    actually calls. Retention runs only after verification.
    """
    if args.save_total_limit != persistent_limit:
        raise AssertionError(('persistent save_total_limit mismatch', args.save_total_limit, persistent_limit))
    import transformers.trainer as trainer_module
    original = trainer_module.rotate_checkpoints

    def blocked(*_args, **_kwargs):
        return None

    trainer_module.rotate_checkpoints = blocked
    try:
        if args.save_total_limit != persistent_limit:
            raise AssertionError('save_total_limit changed before serialization')
        return write()
    finally:
        trainer_module.rotate_checkpoints = original
        if args.save_total_limit != persistent_limit:
            raise AssertionError('save_total_limit changed during serialization')


def quarantine_checkpoint(path, root, error):
    """Move a failed new checkpoint aside. Do not delete it or any older checkpoint."""
    path = Path(path)
    root = Path(root)
    adapter = (root / 'adapter').resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    if path.parent.resolve() != adapter:
        raise RuntimeError('refuse to move a checkpoint outside this segment adapter directory')
    destination = root / 'quarantine' / f'{path.name}-{time.time_ns()}'
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), destination)
    report = {'error': repr(error), 'source': str(path), 'quarantine': str(destination)}
    (destination / 'verification_failure.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    raw = root / 'raw' / 'checkpoint_verification_failure.json'
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return destination


def verified_checkpoints(adapter_dir):
    found = []
    for path in Path(adapter_dir).glob('checkpoint-*'):
        if path.is_dir() and (path / 'continuation_state.json').is_file():
            found.append((int(path.name.rsplit('-', 1)[1]), path.resolve()))
    return [path for _, path in sorted(found)]


def retain_verified(adapter_dir, limit=3, protected=()):
    """Keep the newest verified checkpoints, up to limit. Never delete protected paths."""
    if limit < 1:
        raise ValueError('retention limit must keep at least the newest verified checkpoint')
    protected_paths = {Path(path).resolve() for path in protected}
    verified = verified_checkpoints(adapter_dir)
    if not verified:
        return []
    newest = verified[-1]
    keep = set(verified[-limit:])
    keep.add(newest)
    keep.update(path for path in verified if path in protected_paths)
    deleted = []
    for path in verified:
        if path in keep:
            continue
        shutil.rmtree(path)
        deleted.append(path)
    if not newest.exists():
        raise RuntimeError('retention deleted the newest verified checkpoint')
    for path in protected_paths:
        if path.exists() is False and path in verified:
            raise RuntimeError(('retention deleted a protected checkpoint', path))
    return deleted
