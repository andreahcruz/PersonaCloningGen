"""Load the local base in NF4 and apply a nonzero LoRA to the pinned instruct model.

This checks the transfer path. It does not train and it does not download.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

EXP = Path(__file__).resolve().parents[1]
HUB = Path.home() / ".cache" / "huggingface" / "hub"
BASE = HUB / "models--meta-llama--Llama-3.1-8B" / "snapshots" / "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
INSTRUCT_TOK = HUB / "models--meta-llama--Llama-3.1-8B-Instruct" / "snapshots" / "0e9e39f249a16976918f6564b8830bc894c89659"
PINNED = HUB / "models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit" / "snapshots" / "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = Path(__file__).resolve().parents[3] / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def available_ram() -> int:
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
    return int(status.ullAvailPhys)


def mount_base() -> Path:
    mount = EXP / "base_mount"
    mount.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "generation_config.json", "model.safetensors.index.json"):
        source = BASE / name
        target = mount / name
        if target.exists():
            target.unlink()
        shutil.copyfile(source, target)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        source = INSTRUCT_TOK / name
        target = mount / name
        if target.exists():
            target.unlink()
        shutil.copyfile(source, target)
    for name in (
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
    ):
        target = mount / name
        if target.exists():
            continue
        os.link(BASE / name, target)
    return mount


def release(model) -> None:
    import torch

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import BitsAndBytesConfig
    from unsloth import FastLanguageModel

    before = sha256_file(CHECKPOINT)
    if before != EXPECTED:
        raise RuntimeError("checkpoint 250 changed before the load check")
    if available_ram() < 8 * 1024 ** 3:
        raise RuntimeError(f"available RAM {available_ram()} is below 8 GiB")
    mount = mount_base()
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    torch.cuda.set_per_process_memory_fraction(0.85)
    base, _tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(mount),
        max_seq_length=2048,
        dtype=torch.bfloat16,
        use_exact_model_name=True,
        local_files_only=True,
        quantization_config=quant,
    )
    peft_model = FastLanguageModel.get_peft_model(
        base,
        r=16,
        target_modules=TARGETS,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    found = sorted({
        name.split(".")[-2] if name.endswith(".weight") else name
        for name, _param in peft_model.named_parameters()
        if "lora_" in name
    })
    # A new LoRA has B at zero, so the initial delta is inactive. A nonzero B
    # makes the same matrices observable on the instruct model.
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.01)
    smoke = EXP / "raw" / "smoke_adapter"
    if smoke.exists():
        shutil.rmtree(smoke)
    peft_model.save_pretrained(smoke)
    release(peft_model)
    instruct, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(PINNED),
        max_seq_length=2048,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        use_exact_model_name=True,
        local_files_only=True,
    )
    transferred = PeftModel.from_pretrained(instruct, smoke, local_files_only=True)
    names = [name for name, _param in transferred.named_parameters() if "lora_A" in name or "lora_B" in name]
    modules = {target: sum(1 for name in names if f".{target}.lora_" in name) for target in TARGETS}
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write a blog post in the style of Jason Lemkin about: retention."}],
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(transferred.device)
    transferred.set_adapter("default")
    transferred.enable_adapter_layers()
    with torch.no_grad():
        active = transferred(input_ids=ids).logits[0, -1, :8].float().cpu()
    transferred.disable_adapter_layers()
    with torch.no_grad():
        inactive = transferred(input_ids=ids).logits[0, -1, :8].float().cpu()
    max_abs = float((active - inactive).abs().max())
    report = {
        "status": "PASS" if max_abs > 0 and set(modules) == set(TARGETS) and all(count == 64 for count in modules.values()) else "FAIL",
        "mount": str(mount),
        "weight_links_are_hardlinks": all(os.path.samefile(mount / name, BASE / name) for name in (
            "model-00001-of-00004.safetensors",
            "model-00004-of-00004.safetensors",
        )),
        "base_lora_modules_seen": found,
        "transferred_lora_parameter_counts": modules,
        "chat_template_starts_with_begin_of_text": bool(ids[0, 0].item() == 128000),
        "chat_template_contains_header": bool(128006 in ids[0].tolist()),
        "active_minus_inactive_max_abs": max_abs,
        "adapter_application": "reversible PeftModel load; weights were not merged",
        "checkpoint_250_sha256_before": before,
        "checkpoint_250_sha256_after": sha256_file(CHECKPOINT),
        "checkpoint_250_unchanged": sha256_file(CHECKPOINT) == EXPECTED,
        "available_ram_bytes": available_ram(),
        "gpu_peak_allocated": int(torch.cuda.max_memory_allocated()),
    }
    if report["checkpoint_250_sha256_after"] != EXPECTED:
        report["status"] = "FAIL"
    release(transferred)
    (EXP / "metrics" / "preflight_load.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
