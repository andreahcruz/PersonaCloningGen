"""Process-local policy; retain the installed Unsloth smart checkpoint function."""
from copy import deepcopy


def configure_args(kwargs):
    result = deepcopy(kwargs)
    result['gradient_checkpointing'] = True
    result['gradient_checkpointing_kwargs'] = {'use_reentrant': True}
    return result


def flags(model):
    return {name: bool(module.gradient_checkpointing)
            for name, module in model.named_modules()
            if hasattr(module, 'gradient_checkpointing')}


def restore_training(model):
    model.for_training(use_gradient_checkpointing=True)
    state = flags(model)
    assert state and all(state.values()), 'final model checkpointing disabled'
    return state
