"""CPU-only preprocessing contracts. No model or Unsloth package imports.

Execute verbatim AST-extracted installed functions with minimal CPU namespaces.
This reproduces dataset preprocessing, NOT a full Trainer/GPU worker lifecycle.
canonical-chat.v1 is a proposed preprocessing correction, never auto-activated.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType
import typing

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "host_finetune/.venv/Lib/site-packages"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract(path, name, namespace):
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    if len(nodes) != 1:
        raise ValueError(f"expected one {name}, got {len(nodes)}")
    node = copy.deepcopy(nodes[0])
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


def installed_functions():
    import torch
    import datasets
    from datasets import Dataset, IterableDataset
    ns = {**vars(typing), "torch": torch, "Dataset": Dataset, "IterableDataset": IterableDataset,
          "__name__": "token_contract_extracted", "__package__": "token_contract_cpu"}
    prepare = extract(ROOT / "unsloth_compiled_cache/UnslothSFTTrainer.py", "_prepare_dataset", ns)
    utils = SITE / "unsloth_zoo/dataset_utils.py"
    for name in ("_longest_common_sublist", "_find_common_token_ids", "train_on_responses_only"):
        extract(utils, name, ns)
    # Resolve the original relative import to the original CPU-only checker.
    # No real unsloth_zoo package initialization and no no-op substitution.
    training_ns = {"datasets": datasets, "torch": torch}
    check = extract(SITE / "unsloth_zoo/training_utils.py", "fix_zero_training_loss", training_ns)
    parent = ModuleType("token_contract_cpu")
    parent.__path__ = []
    module = ModuleType("token_contract_cpu.training_utils")
    module.fix_zero_training_loss = check
    sys.modules[parent.__name__] = parent
    sys.modules[module.__name__] = module
    return prepare, ns["train_on_responses_only"]


def prepare_fixture(tokenizer, row, capacity, mode="legacy-observed.v1"):
    from datasets import Dataset
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    from host_finetune.llama_chat_format import training_text_from_row, unsloth_response_markers
    rendered = training_text_from_row(tokenizer, row["instruction"], row.get("input", ""), row["output"])
    canonical = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    prepare, mask = installed_functions()
    args = SimpleNamespace(max_length=capacity, dataset_text_field="text", dataset_num_proc=None,
                           packing=False, padding_free=True, remove_unused_columns=False)
    original_collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id, padding_free=True)
    holder = SimpleNamespace(args=args, processing_class=tokenizer, data_collator=original_collator)
    if mode == "legacy-observed.v1":
        dataset = Dataset.from_list([{"text": rendered}])
    elif mode == "canonical-chat.v1":
        if len(canonical) > capacity:
            raise ValueError("capacity exceeded; refusing truncation")
        dataset = Dataset.from_list([{"input_ids": canonical}])
    else:
        raise ValueError("unknown explicit contract")
    prepared = prepare(holder, dataset, tokenizer, args, False, None, "CPU fixture")
    holder.train_dataset = prepared
    holder.eval_dataset = prepared
    user, assistant = unsloth_response_markers(tokenizer)
    mask(holder, instruction_part=user, response_part=assistant, num_proc=None)
    if len(holder.train_dataset) != 1:
        raise ValueError("masking discarded fixture")
    example = holder.train_dataset[0]
    batch = holder.data_collator([example])
    header = tokenizer(assistant, add_special_tokens=False)["input_ids"]
    locations = [i + len(header) for i in range(len(canonical) - len(header) + 1) if canonical[i:i+len(header)] == header]
    if len(locations) != 1:
        raise ValueError("ambiguous assistant header")
    start = locations[0]
    labels = [-100] * start + canonical[start:]
    decoded_body = tokenizer.decode(canonical[start:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    body_equal = decoded_body == row["output"].strip()
    ids = example["input_ids"]
    mismatch = next((i for i, (a, b) in enumerate(zip(canonical, ids)) if a != b), None)
    if mismatch is None and len(canonical) != len(ids):
        mismatch = min(len(canonical), len(ids))
    return {"contract": mode, "source_file": row.get("source_file"), "source_line": row.get("source_line"),
            "document_sha256": hashlib.sha256(row["output"].encode()).hexdigest(), "capacity": capacity,
            "reference_ids": canonical, "prepared_ids": ids, "reference_labels": labels,
            "prepared_labels": example["labels"], "batch": {k: v.tolist() for k, v in batch.items()},
            "reference_length": len(canonical), "prepared_length": len(ids),
            "reference_supervised": sum(l != -100 for l in labels),
            "decoded_body_matches_source": body_equal,
            "prepared_supervised": sum(l != -100 for l in example["labels"]),
            "first_mismatch": mismatch, "mismatch_neighborhood": None if mismatch is None else {
                "reference": canonical[max(0,mismatch-3):mismatch+5], "prepared": ids[max(0,mismatch-3):mismatch+5]},
            "special_positions": {name: [i for i,t in enumerate(ids) if t == token] for name,token in {
                "BOS": tokenizer.bos_token_id, "EOT": tokenizer.convert_tokens_to_ids("<|eot_id|>")}.items()},
            "all_special_positions": {tokenizer.convert_ids_to_tokens(t): [i for i,x in enumerate(ids) if x == t]
                                      for t in set(ids) & set(tokenizer.all_special_ids)},
            "initial_collator": type(original_collator).__name__, "final_collator": type(holder.data_collator).__name__,
            "padding_free_arg": args.padding_free, "final_padding_free": getattr(holder.data_collator,"padding_free",False),
            "assistant_start": start}


def validate(record, tokenizer):
    """Strict canonical-chat.v1, no token difference allowances."""
    ids = record["prepared_ids"]
    labels = record["prepared_labels"]
    if ids != record["reference_ids"]:
        raise ValueError("token sequence differs from canonical chat")
    if ids.count(tokenizer.bos_token_id) != 1 or ids[0] != tokenizer.bos_token_id:
        raise ValueError("BOS multiplicity")
    if len(ids) > record["capacity"]:
        raise ValueError("capacity exceeded")
    if labels != record["reference_labels"]:
        raise ValueError("assistant supervision mismatch")
    if not record["decoded_body_matches_source"]:
        raise ValueError("decoded target differs from full source body")
    start = record["assistant_start"]
    if start < 1 or labels[start] != ids[start]:
        raise ValueError("first target missing under causal shift")
    # CE uses logits[i-1] -> labels[i], so position start is supervised.
    if sum(l != -100 for l in labels[1:]) != record["reference_supervised"]:
        raise ValueError("causal-shift coverage")
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if ids[-1] != eot or labels[-1] != eot or sum(l == eot for l in labels) != 1:
        raise ValueError("true document ending supervision")
    batch = record["batch"]
    if batch["input_ids"] != [ids] or batch["labels"] != [labels]:
        raise ValueError("collator alignment")
    if "attention_mask" in batch and batch["attention_mask"] != [[1] * len(ids)]:
        raise ValueError("attention mask mismatch")
    if "position_ids" in batch and batch["position_ids"] != [list(range(len(ids)))]:
        raise ValueError("position mismatch")
    return True


def capture_and_validate(record, tokenizer, path):
    """Evidence is durable before a failed correctness assertion; never normalize IDs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return validate(record, tokenizer)
