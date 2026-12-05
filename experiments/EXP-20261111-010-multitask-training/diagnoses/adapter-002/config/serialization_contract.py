"""Restricted argument round-trip; no custom configuration class or unsafe load."""
import json
from pathlib import Path
from checkpoint_policy import configure_args


def install_policy(ft):
    original_class = ft.SFTConfig
    original_filter = ft._filter_sft_config_kwargs
    def filtered(kwargs):
        if not isinstance(kwargs, dict):
            raise TypeError('configuration must be a dictionary')
        if 'max_length' in kwargs and (type(kwargs['max_length']) is not int or kwargs['max_length'] <= 0):
            raise ValueError('max_length must be a positive integer')
        result = configure_args(original_filter(kwargs))
        assert result['gradient_checkpointing'] is True
        assert result['gradient_checkpointing_kwargs'] == {'use_reentrant': True}
        return result
    ft._filter_sft_config_kwargs = filtered
    assert ft.SFTConfig is original_class
    return original_class


def round_trip(args, path, original_class):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exact operation used by Trainer._save. Never deserialize arbitrary files.
    torch.save(args, path)
    return verify_saved_args(args, path, original_class)


def verify_saved_args(args, path, original_class):
    import torch
    from transformers.trainer_utils import SchedulerType, HubStrategy, IntervalStrategy, SaveStrategy
    from transformers.training_args import OptimizerNames
    from transformers.trainer_pt_utils import AcceleratorConfig
    from accelerate.state import PartialState
    from accelerate.utils.dataclasses import DistributedType
    assert type(args) is original_class and '<locals>' not in original_class.__qualname__
    known = [original_class, SchedulerType, HubStrategy, IntervalStrategy, SaveStrategy,
             OptimizerNames, AcceleratorConfig, PartialState, DistributedType]
    allowed = {c.__module__ + '.' + c.__qualname__ for c in known}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    globals_found = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    assert globals_found <= allowed, f'unexpected serialized globals: {globals_found - allowed}'
    with torch.serialization.safe_globals(known):
        restored = torch.load(path, map_location='cpu', weights_only=True)
    assert type(restored) is original_class
    before, after = args.to_dict(), restored.to_dict()
    assert before == after, 'configuration round-trip changed fields'
    assert restored.gradient_checkpointing is True
    assert restored.gradient_checkpointing_kwargs == {'use_reentrant': True}
    result = {'status': 'PASS', 'schema': 'sftconfig-roundtrip.v1',
              'class': original_class.__module__ + '.' + original_class.__qualname__,
              'fields_compared': len(before), 'safe_globals': sorted(globals_found),
              'weights_only': True, 'config': before}
    path.with_suffix('.json').write_text(json.dumps(result, indent=2, default=str), encoding='utf-8')
    return result
