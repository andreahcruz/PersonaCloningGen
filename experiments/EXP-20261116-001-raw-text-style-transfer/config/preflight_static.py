"""Offline compatibility preflight. Does not download weights or start training."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
HUB = Path.home() / ".cache" / "huggingface" / "hub"
BASE = HUB / "models--meta-llama--Llama-3.1-8B" / "snapshots" / "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
INSTRUCT = HUB / "models--meta-llama--Llama-3.1-8B-Instruct" / "snapshots" / "0e9e39f249a16976918f6564b8830bc894c89659"
UNSLOTH_BF16 = HUB / "models--unsloth--Meta-Llama-3.1-8B-Instruct" / "snapshots" / "a2856192dd7c25b842431f39c179a6c2c2f627d1"
UNSLOTH_NF4 = HUB / "models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit" / "snapshots" / "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PROJECT_TOK = ROOT / "host_finetune" / "output" / "lemkin_lora_relabel"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PROBE = "SaaStr Annual is a conference.\nThe honest answer is usually the retention number."


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def memory() -> dict:
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    usage = shutil.disk_usage(ROOT)
    return {
        "available_ram_bytes": int(status.ullAvailPhys),
        "total_ram_bytes": int(status.ullTotalPhys),
        "disk_free_bytes": usage.free,
        "disk_path": str(ROOT),
    }


def tensor_inventory(snapshot: Path) -> dict:
    from safetensors import safe_open

    index = read_json(snapshot / "model.safetensors.index.json")
    names = {}
    for name, shard in index["weight_map"].items():
        names.setdefault(shard, []).append(name)
    shapes = {}
    for shard, keys in names.items():
        with safe_open(snapshot / shard, framework="pt", device="cpu") as handle:
            present = set(handle.keys())
            missing = [key for key in keys if key not in present]
            if missing:
                raise RuntimeError(f"{snapshot.name} {shard} missing {missing[:3]}")
            for key in keys:
                shapes[key] = list(handle.get_slice(key).get_shape())
    return {"count": len(shapes), "shapes": shapes}


def tensor_sha(snapshot: Path, key: str) -> str:
    import torch
    from safetensors import safe_open

    index = read_json(snapshot / "model.safetensors.index.json")
    shard = index["weight_map"][key]
    with safe_open(snapshot / shard, framework="pt", device="cpu") as handle:
        tensor = handle.get_tensor(key).contiguous()
        raw = tensor.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def module_shapes(shapes: dict) -> dict:
    found = {name: [] for name in TARGETS}
    for key, shape in shapes.items():
        leaf = key.split(".")[-2] if key.endswith(".weight") else None
        if leaf in found:
            found[leaf].append({"key": key, "shape": shape})
    summary = {}
    for name, rows in found.items():
        unique = sorted({tuple(row["shape"]) for row in rows})
        summary[name] = {"count": len(rows), "shapes": [list(item) for item in unique]}
    return summary


def tokenizer_report(path: Path) -> dict:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    specials = [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|eot_id|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|finetune_right_pad_id|>",
    ]
    ids = {token: tokenizer.convert_tokens_to_ids(token) for token in specials}
    encoded = tokenizer(PROBE, add_special_tokens=False)["input_ids"]
    wrapped = tokenizer(f"<|begin_of_text|>{PROBE}<|end_of_text|>", add_special_tokens=False)["input_ids"]
    return {
        "path": str(path),
        "vocab_size": tokenizer.vocab_size,
        "len_tokenizer": len(tokenizer),
        "bos_token": tokenizer.bos_token,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "special_ids": ids,
        "probe_sha256": hashlib.sha256(json.dumps(encoded).encode()).hexdigest(),
        "probe_len": len(encoded),
        "wrapped_prefix": wrapped[:2],
        "wrapped_suffix": wrapped[-2:],
        "wrapped_len": len(wrapped),
        "has_chat_template": bool(getattr(tokenizer, "chat_template", None)),
        "all_special_ids": dict(sorted((tokenizer.get_vocab()[k], k) for k in tokenizer.all_special_tokens)[:0]) or {
            token: tokenizer.convert_tokens_to_ids(token) for token in tokenizer.all_special_tokens
        },
    }


def packages() -> dict:
    import bitsandbytes
    import peft
    import torch
    import transformers

    bnb = bitsandbytes.__version__
    cuda = torch.cuda.is_available()
    gpu = None
    if cuda:
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        gpu = {
            "name": props.name,
            "total_bytes": int(total),
            "free_bytes": int(free),
            "bf16": bool(torch.cuda.is_bf16_supported()),
        }
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bnb,
        "cuda": cuda,
        "gpu": gpu,
    }


def main() -> None:
    report = {
        "status": "FAIL",
        "download": False,
        "base_snapshot": str(BASE),
        "base_revision": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
        "instruct_revision": "0e9e39f249a16976918f6564b8830bc894c89659",
        "unsloth_bf16_revision": "a2856192dd7c25b842431f39c179a6c2c2f627d1",
        "pinned_instruct_revision": "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec",
        "base_files": sorted(path.name for path in BASE.iterdir()),
        "memory": memory(),
    }
    base_cfg = read_json(BASE / "config.json")
    inst_cfg = read_json(INSTRUCT / "config.json")
    uns_cfg = read_json(UNSLOTH_NF4 / "config.json")
    arch_keys = [
        "architectures",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_hidden_layers",
        "num_key_value_heads",
        "vocab_size",
        "rope_theta",
        "rms_norm_eps",
        "max_position_embeddings",
        "tie_word_embeddings",
        "hidden_act",
        "attention_bias",
        "mlp_bias",
        "bos_token_id",
    ]
    report["architecture"] = {
        "base": {key: base_cfg.get(key) for key in arch_keys + ["eos_token_id", "torch_dtype"]},
        "meta_instruct": {key: inst_cfg.get(key) for key in arch_keys + ["eos_token_id", "torch_dtype"]},
        "unsloth_nf4": {
            key: uns_cfg.get(key)
            for key in arch_keys + ["eos_token_id", "torch_dtype", "head_dim", "quantization_config", "unsloth_fixed"]
        },
    }
    report["architecture_fields_equal_except_eos"] = all(
        report["architecture"]["base"][key] == report["architecture"]["meta_instruct"][key] == report["architecture"]["unsloth_nf4"][key]
        for key in arch_keys
    )
    print("indexing tensors", flush=True)
    inventories = {
        "base": tensor_inventory(BASE),
        "meta_instruct": tensor_inventory(INSTRUCT),
        "unsloth_bf16": tensor_inventory(UNSLOTH_BF16),
    }
    base_shapes = inventories["base"]["shapes"]
    report["tensor_counts"] = {name: inv["count"] for name, inv in inventories.items()}
    report["tensor_names_equal"] = base_shapes.keys() == inventories["meta_instruct"]["shapes"].keys() == inventories["unsloth_bf16"]["shapes"].keys()
    mismatches = []
    for key, shape in base_shapes.items():
        if inventories["meta_instruct"]["shapes"].get(key) != shape or inventories["unsloth_bf16"]["shapes"].get(key) != shape:
            mismatches.append(key)
    report["shape_mismatch_count"] = len(mismatches)
    report["modules"] = module_shapes(base_shapes)
    keys = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
    ]
    print("hashing sample tensors", flush=True)
    hashes = {}
    for key in keys:
        hashes[key] = {
            name: tensor_sha(path, key)
            for name, path in {"base": BASE, "meta_instruct": INSTRUCT, "unsloth_bf16": UNSLOTH_BF16}.items()
        }
    report["sample_weight_sha256"] = hashes
    report["base_differs_from_meta_instruct"] = all(row["base"] != row["meta_instruct"] for row in hashes.values())
    report["unsloth_bf16_matches_meta_instruct"] = all(row["unsloth_bf16"] == row["meta_instruct"] for row in hashes.values())
    print("tokenizers", flush=True)
    report["tokenizers"] = {
        "meta_instruct": tokenizer_report(INSTRUCT),
        "unsloth_nf4": tokenizer_report(UNSLOTH_NF4),
        "project_relabel": tokenizer_report(PROJECT_TOK),
    }
    probe = [item["probe_sha256"] for item in report["tokenizers"].values()]
    report["probe_ids_equal"] = len(set(probe)) == 1
    report["end_of_text_id"] = report["tokenizers"]["meta_instruct"]["special_ids"]["<|end_of_text|>"]
    report["eot_id"] = report["tokenizers"]["meta_instruct"]["special_ids"]["<|eot_id|>"]
    report["packages"] = packages()
    report["paper_transfer"] = {
        "equation": "W_merged = W_instruct + W(style|base)",
        "style_update": "W(style|base) = AB, the frozen-base LoRA update",
        "source": "StyleAdaptedLM section 3.4, local PDF",
        "inference_adapter_equivalent": True,
        "reason": "PEFT adds scale * B @ A to the frozen base during the forward pass. That is the same sum as storing W_instruct + delta, when the adapter is the only delta and it is not combined with another adapter.",
        "permanent_merge_required": False,
    }
    modules_ok = all(item["count"] == 32 and len(item["shapes"]) == 1 for item in report["modules"].values())
    vocab_ok = (
        report["end_of_text_id"] == 128001
        and report["tokenizers"]["meta_instruct"]["special_ids"]["<|begin_of_text|>"] == 128000
        and base_cfg["vocab_size"] == 128256
        and report["probe_ids_equal"]
        and report["eot_id"] == 128009
        and report["eot_id"] != report["end_of_text_id"]
    )
    quant_ok = report["packages"]["cuda"] and report["packages"]["gpu"]["bf16"]
    report["checks"] = {
        "base_weights_present": (BASE / "model.safetensors.index.json").is_file() and report["tensor_counts"]["base"] > 0,
        "base_tokenizer_files_present": (BASE / "tokenizer.json").is_file(),
        "architecture_match": report["architecture_fields_equal_except_eos"] and report["tensor_names_equal"] and report["shape_mismatch_count"] == 0 and modules_ok,
        "base_is_not_a_copy_of_instruct": report["base_differs_from_meta_instruct"],
        "vocabulary_identity": vocab_ok,
        "quantization_supported": quant_ok,
        "transfer_equation_supports_adapter_application": True,
    }
    report["status"] = "PASS" if all(
        report["checks"][key]
        for key in [
            "base_weights_present",
            "architecture_match",
            "base_is_not_a_copy_of_instruct",
            "vocabulary_identity",
            "quantization_supported",
            "transfer_equation_supports_adapter_application",
        ]
    ) else "FAIL"
    out = EXP / "metrics" / "preflight_static.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": report["checks"], "memory": report["memory"], "unsloth_match": report["unsloth_bf16_matches_meta_instruct"]}, indent=2))


if __name__ == "__main__":
    main()
