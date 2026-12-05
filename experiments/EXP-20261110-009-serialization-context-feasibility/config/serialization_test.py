"""Actual patched library arguments only; never loads model weights."""
import ast
import copy
import importlib.util
import json
import os
import sys
from pathlib import Path
import psutil

R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location('gate_only', R/'config/run.py')
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
resources = gate.resources()
own = {psutil.Process().pid, *[p.pid for p in psutil.Process().parents()]}
jobs = [p.info for p in psutil.process_iter(['pid','name','cmdline'])
        if p.pid not in own and 'python' in (p.info['name'] or '').lower()]
gate.dump(R/'raw/preflight.json', {'resources': resources, 'other_python_jobs': jobs})
assert not jobs and gate.safe(resources) and resources['ram_available_bytes'] >= 16*1024**3
os.environ.update(json.loads((R/'config/512/environment.json').read_text()))
from host_finetune import finetune as ft
from serialization_contract import install_policy, round_trip
original_class = install_policy(ft)
# Execute the exact argument-construction block used by finetune.main, without
# executing loading, PEFT, dataset or Trainer operations.
tree = ast.parse((REPO/'host_finetune/finetune.py').read_text(encoding='utf-8'))
main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
def assigned(node, name):
    return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
start = next(i for i,n in enumerate(main.body) if assigned(n, 'bf16_ok'))
end = next(i for i,n in enumerate(main.body) if assigned(n, 'sft_args'))
namespace = dict(vars(ft))
namespace.update(eval_steps=ft._resolve_eval_steps(), packing_effective=False)
block = ast.fix_missing_locations(ast.Module(body=copy.deepcopy(main.body[start:end+1]), type_ignores=[]))
exec(compile(block, str(REPO/'host_finetune/finetune.py'), 'exec'), namespace)
args = namespace['sft_args']
result = round_trip(args, R/'raw/serialization_preflight/training_args.bin', original_class)
rejected = []
for bad in [None, {'max_length': 0}, {'max_length': -1}, {'max_length': '512'}]:
    try: ft._filter_sft_config_kwargs(bad)
    except (TypeError, ValueError): rejected.append(repr(bad))
    else: raise AssertionError('malformed configuration accepted')
bad = dict(namespace['cfg_fields'], optim='invalid-optimizer')
try: original_class(**ft._filter_sft_config_kwargs(bad))
except ValueError: rejected.append('invalid optimizer')
else: raise AssertionError('invalid optimizer accepted')
assert args.max_length == 512 and args.per_device_train_batch_size == 1 and args.gradient_accumulation_steps == 16
result.update(malformed_rejected=rejected, torch_version=ft.torch.__version__, model_loaded=False,
              method='Exact shared main argument AST block; same original class, filter-policy and round_trip helper as actual worker')
gate.dump(R/'metrics/serialization_test.json', result)
print('PASS: actual installed SFTConfig restricted round-trip, exact argument construction and malformed cases; no model loaded', flush=True)
