"""Exact installed mode helpers on a CPU fixture, NOT a real trainer/model run."""
import ast
import functools
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
sys.path.insert(0, str(REPO))
import torch
from host_finetune.tokenization_contract import extract, SITE, sha
from checkpoint_policy import configure_args, flags, restore_training

assert os.environ.get('CUDA_VISIBLE_DEVICES') == '-1'
llama = SITE / 'unsloth/models/llama.py'
trainer = REPO / 'unsloth_compiled_cache/UnslothSFTTrainer.py'
ns = {}
training = extract(llama, 'for_training', ns)
inference = extract(llama, 'for_inference', ns)
wrap = extract(trainer, 'prepare_for_training_mode', {
    'functools': functools,
    'reset_unsloth_gradient_checkpointing_buffers': lambda: None,
})

class Fixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(2, 2)
        self.gradient_checkpointing = True
        self.model.gradient_checkpointing = True
        self.for_training = functools.partial(training, self)
        self.for_inference = functools.partial(inference, self)

tree = ast.parse(trainer.read_text(encoding='utf-8'))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'UnslothSFTTrainer')
init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
# Execute only exact installed mode-switch statements. Full constructor is not executed.
statements = [n for n in init.body if isinstance(n, ast.If) and any(
    isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)
    and x.func.attr in ('for_training', 'for_inference') for x in ast.walk(n))]
assert len(statements) >= 2
traces = {}
for enabled in (False, True):
    model = Fixture()
    args = SimpleNamespace(gradient_checkpointing=enabled)
    trace = [{'phase': 'synthetic post-PEFT initial state', 'flags': flags(model)}]
    for statement in statements:
        exec(compile(ast.fix_missing_locations(ast.Module(body=[statement], type_ignores=[])), str(trainer), 'exec'), {'model': model, 'args': args})
        trace.append({'phase': 'constructor mode statement', 'line': statement.lineno, 'flags': flags(model)})
    assert not any(flags(model).values()), 'constructor should finish inference mode'
    holder = SimpleNamespace(model=model, args=args)
    if enabled:
        restore_training(model)
    observed = wrap(lambda self: flags(self.model))(holder)
    assert all(v == enabled for v in observed.values())
    trace.append({'phase': 'inside exact train-entry wrapper', 'flags': observed})
    traces[str(enabled)] = trace

original = {'gradient_checkpointing': False, 'optim': 'adamw_8bit', 'seed': 42,
            'per_device_train_batch_size': 1, 'gradient_accumulation_steps': 16}
corrected = configure_args(original)
assert original['gradient_checkpointing'] is False
assert all(corrected[k] == v for k, v in original.items() if k != 'gradient_checkpointing')
assert corrected['gradient_checkpointing_kwargs'] == {'use_reentrant': True}

# Demonstrate the recomputation observer on supported PyTorch CPU checkpointing.
# This is NOT proof of the installed Unsloth offload implementation.
from torch.utils.checkpoint import checkpoint
events = []
x = torch.ones(4, requires_grad=True)
def operation(t):
    events.append(torch.is_grad_enabled())
    return t.square()
checkpoint(operation, x, use_reentrant=True).sum().backward()
assert events == [False, True]
assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
# Exercise the installed HF layer wrapper itself, on a tiny CPU operation.
layers_path = SITE / 'transformers/modeling_layers.py'
layer_tree = ast.parse(layers_path.read_text(encoding='utf-8'))
layer_node = next(n for n in layer_tree.body if isinstance(n, ast.ClassDef)
                  and n.name == 'GradientCheckpointingLayer')
layer_ns = {'nn': torch.nn, 'partial': functools.partial,
            'logger': SimpleNamespace(warning_once=lambda text: None)}
exec(compile(ast.fix_missing_locations(ast.Module(body=[layer_node], type_ignores=[])), str(layers_path), 'exec'), layer_ns)
layer_events = []
class CheckpointedLayer(layer_ns['GradientCheckpointingLayer']):
    def forward(self, hidden_states):
        layer_events.append(torch.is_grad_enabled())
        return hidden_states.square()
layer = CheckpointedLayer()
layer.gradient_checkpointing = True
layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=True)
layer(torch.ones(4, requires_grad=True)).sum().backward()
assert layer_events == [False, True], 'nested or missing checkpoint execution'
assert not torch.cuda.is_initialized() and 'unsloth' not in sys.modules
result = {'status': 'PASS', 'scope': 'source-extracted helpers and constructor statements on CPU fixture; not full SFTTrainer',
          'traces': traces, 'cpu_recompute_observer': events,
          'installed_HF_layer_recompute_observer': layer_events, 'cuda_initialized': False,
          'sources': {str(p.relative_to(REPO)): sha(p) for p in (llama, trainer, layers_path)},
          'limitations': ['PEFT attachment, smart offload, actual model backward and memory savings require GPU verification.']}
(R / 'metrics/cpu_lifecycle.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print('PASS: installed lifecycle overwrite, corrected train entry, CPU recomputation observer')
