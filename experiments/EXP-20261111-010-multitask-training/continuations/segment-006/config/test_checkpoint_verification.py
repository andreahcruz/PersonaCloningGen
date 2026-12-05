"""CPU regression for the segment-004 save_total_limit round-trip failure."""
import json
import os
import shutil
import tempfile
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from checkpoint_save import (
    assert_adapter_configs_equivalent,
    diagnose_adapter_configs,
    quarantine_checkpoint,
    reject_identity_change,
    retain_verified,
    save_without_mutating_args,
)
from serialization_contract import verify_saved_args


DATASET = 'ff0a5894b2ec8aa7990509082338550bc5640cf36f29f54b060419b5b7816922'


def identity(**overrides):
    base = {
        'learning_rate': 0.0001,
        'scheduler_horizon': 250,
        'sampler_cursor': 1600,
        'gradient_accumulation_steps': 16,
        'eval_steps': 50,
        'save_steps': 25,
        'bf16': True,
        'fp16': False,
        'loss_normalization': 'assistant_token_weighted',
        'dataset_sha256': DATASET,
    }
    base.update(overrides)
    return base


def differing(before, after):
    keys = set(before) | set(after)
    return sorted(key for key in keys if before.get(key) != after.get(key))


def test_reproduced_mismatch_and_corrected_save():
    import torch
    from trl import SFTConfig
    root = Path(tempfile.mkdtemp(prefix='segment005-args-'))
    try:
        args = SFTConfig(
            output_dir=str(root / 'out'),
            learning_rate=0.0001,
            max_steps=250,
            warmup_steps=8,
            lr_scheduler_type='cosine',
            gradient_accumulation_steps=16,
            per_device_train_batch_size=1,
            bf16=False,
            fp16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': True},
            eval_steps=50,
            save_steps=25,
            save_strategy='steps',
            eval_strategy='steps',
            save_total_limit=3,
            optim='adamw_torch',
            report_to=[],
            seed=42,
        )
        from accelerate.state import PartialState
        from accelerate.utils.dataclasses import DistributedType
        from transformers.trainer_pt_utils import AcceleratorConfig
        from transformers.trainer_utils import HubStrategy, IntervalStrategy, SaveStrategy, SchedulerType
        from transformers.training_args import OptimizerNames
        original = type(args)
        known = [original, SchedulerType, HubStrategy, IntervalStrategy, SaveStrategy, OptimizerNames, AcceleratorConfig, PartialState, DistributedType]
        persistent = args.to_dict()
        bug = root / 'bug' / 'training_args.bin'
        bug.parent.mkdir()
        args.save_total_limit = 0
        torch.save(args, bug)
        args.save_total_limit = 3
        with torch.serialization.safe_globals(known):
            restored = torch.load(bug, map_location='cpu', weights_only=True)
        assert differing(persistent, restored.to_dict()) == ['save_total_limit']
        assert restored.save_total_limit == 0 and args.save_total_limit == 3
        try:
            verify_saved_args(args, bug, original)
            raise AssertionError('temporary save_total_limit=0 was accepted')
        except AssertionError as exc:
            assert 'configuration round-trip changed fields' in str(exc)
        corrected = root / 'corrected' / 'training_args.bin'

        def write():
            corrected.parent.mkdir()
            torch.save(args, corrected)

        save_without_mutating_args(args, write, persistent_limit=3)
        result = verify_saved_args(args, corrected, original)
        assert result['status'] == 'PASS'
        assert args.save_total_limit == 3
        with torch.serialization.safe_globals(known):
            saved = torch.load(corrected, map_location='cpu', weights_only=True)
        assert saved.save_total_limit == 3
        assert differing(args.to_dict(), saved.to_dict()) == []
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_rotation_is_not_done_by_mutating_args():
    import transformers.trainer as trainer_module
    calls = []
    original = trainer_module.rotate_checkpoints

    def spy(*args, **kwargs):
        calls.append((args, kwargs))

    class Args:
        save_total_limit = 3

    trainer_module.rotate_checkpoints = spy
    try:
        def write():
            trainer_module.rotate_checkpoints(output_dir='adapter', save_total_limit=3)
            assert Args.save_total_limit == 3

        save_without_mutating_args(Args, write, persistent_limit=3)
    finally:
        trainer_module.rotate_checkpoints = original
    assert calls == []
    assert Args.save_total_limit == 3


def test_scientific_changes_are_rejected():
    expected = identity()
    assert reject_identity_change(expected, identity()) is True
    mutations = {
        'learning_rate': 0.001,
        'scheduler_horizon': 100,
        'sampler_cursor': 1599,
        'gradient_accumulation_steps': 8,
    }
    for key, value in mutations.items():
        try:
            reject_identity_change(expected, identity(**{key: value}))
        except AssertionError as exc:
            assert key in str(exc)
        else:
            raise AssertionError(('change was accepted', key))


def test_retention_and_quarantine():
    root = Path(tempfile.mkdtemp(prefix='segment005-retain-'))
    try:
        adapter = root / 'adapter'
        protected = adapter / 'checkpoint-100'
        for step in (100, 125, 150, 175, 200):
            path = adapter / f'checkpoint-{step}'
            path.mkdir(parents=True)
            (path / 'continuation_state.json').write_text(json.dumps({'step': step}), encoding='utf-8')
            (path / 'adapter_model.safetensors').write_text('weights', encoding='utf-8')
        deleted = retain_verified(adapter, limit=3, protected=(protected,))
        assert [path.name for path in deleted] == ['checkpoint-125']
        assert protected.is_dir() and (adapter / 'checkpoint-200').is_dir()
        assert not (adapter / 'checkpoint-125').exists()
        failed = adapter / 'checkpoint-225'
        failed.mkdir()
        (failed / 'training_args.bin').write_text('incomplete', encoding='utf-8')
        try:
            raise AssertionError('configuration round-trip changed fields')
        except AssertionError as exc:
            quarantined = quarantine_checkpoint(failed, root, exc)
        assert not failed.exists()
        assert (quarantined / 'training_args.bin').read_text(encoding='utf-8') == 'incomplete'
        report = json.loads((quarantined / 'verification_failure.json').read_text(encoding='utf-8'))
        assert 'configuration round-trip changed fields' in report['error']
        assert (root / 'raw' / 'checkpoint_verification_failure.json').is_file()
        remain = retain_verified(adapter, limit=3, protected=(protected,))
        assert remain == []
        assert (adapter / 'checkpoint-200' / 'continuation_state.json').is_file()
        assert protected.is_dir()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_step125_adapter_order_and_lora_rejection():
    continuations = Path(__file__).resolve().parents[2]
    reference = json.loads((continuations / 'segment-003/adapter/checkpoint-100/adapter_config.json').read_text(encoding='utf-8'))
    saved = next((continuations / 'segment-005/quarantine').glob('checkpoint-125-*/adapter_config.json'))
    candidate = json.loads(saved.read_text(encoding='utf-8'))
    diagnosis = diagnose_adapter_configs(reference, candidate)
    assert diagnosis['raw_fields_that_differ'] == ['target_modules']
    assert diagnosis['canonical_equal'] is True
    assert diagnosis['cause'] == 'peft_set_serialization_order'
    assert set(diagnosis['raw_differences'][0]['reference']) == set(diagnosis['raw_differences'][0]['candidate'])
    assert diagnosis['raw_differences'][0]['reference'] != diagnosis['raw_differences'][0]['candidate']
    assert_adapter_configs_equivalent(reference, candidate)
    reloaded = json.loads(json.dumps(candidate, indent=2, sort_keys=True))
    assert_adapter_configs_equivalent(reference, reloaded)
    for change in (
        {'r': 32},
        {'lora_alpha': 16},
        {'lora_dropout': 0.1},
        {'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj']},
    ):
        altered = json.loads(json.dumps(candidate))
        altered.update(change)
        try:
            assert_adapter_configs_equivalent(reference, altered)
        except AssertionError as exc:
            assert 'adapter configuration changed' in str(exc)
        else:
            raise AssertionError(('LoRA change was accepted', change))
    report_path = Path(__file__).resolve().parents[1] / 'raw' / 'adapter_config_diagnosis.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(diagnosis, indent=2) + '\n', encoding='utf-8')


def main():
    test_reproduced_mismatch_and_corrected_save()
    test_rotation_is_not_done_by_mutating_args()
    test_scientific_changes_are_rejected()
    test_retention_and_quarantine()
    test_step125_adapter_order_and_lora_rejection()
    print(json.dumps({'status': 'PASS', 'device': 'cpu', 'model_loaded': False}))


if __name__ == '__main__':
    main()
