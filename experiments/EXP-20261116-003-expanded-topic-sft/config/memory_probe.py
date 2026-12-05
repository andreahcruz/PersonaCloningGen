"""One-step memory probe for the current QLoRA configuration.

Does not read or write checkpoints, datasets, or optimizer state.
Sequence lengths are the measured window maxima from the interrupted run,
plus the longest training document. Numerics are not comparable to training.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONUTF8"] = "1"
os.environ["UNSLOTH_DISABLE_AUTO_PADDING_FREE"] = "1"
os.environ["UNSLOTH_CE_LOSS_TARGET_GB"] = "1.5"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LENGTHS = [512, 512, 5023, 6002, 7305, 13494]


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
    return int(status.ullAvailPhys), int(status.ullAvailPageFile), int(status.ullTotalPageFile)


def snapshot(torch, length, seconds, phase):
    free_b, total_b = torch.cuda.mem_get_info()
    stats = torch.cuda.memory_stats()
    ram, page_free, page_total = available_ram()
    return {
        "phase": phase,
        "sequence_length": length,
        "seconds": round(seconds, 3),
        "gpu_free_bytes": int(free_b),
        "gpu_total_bytes": int(total_b),
        "allocated": int(torch.cuda.memory_allocated()),
        "reserved": int(torch.cuda.memory_reserved()),
        "max_allocated": int(torch.cuda.max_memory_allocated()),
        "max_reserved": int(torch.cuda.max_memory_reserved()),
        "inactive_split": int(stats.get("inactive_split_bytes.all.current", 0)),
        "available_ram_bytes": ram,
        "available_pagefile_bytes": page_free,
        "total_pagefile_bytes": page_total,
    }


def main() -> None:
    sys.path.insert(0, str(ROOT))
    import unsloth  # noqa: F401
    from bitsandbytes.optim import AdamW8bit
    from unsloth import FastLanguageModel
    import torch

    out = EXP / "metrics" / "memory_probe.json"
    report = {"status": "FAIL", "steps": [], "notes": []}
    try:
        free_b, total_b = torch.cuda.mem_get_info()
        report["gpu_free_before_load"] = int(free_b)
        report["gpu_total_bytes"] = int(total_b)
        report["ram_before_load"] = available_ram()[0]
        if free_b < 8 * 1024 ** 3:
            raise RuntimeError(f"GPU free {free_b} is below 8 GiB; probe not started")
        model, _tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(PINNED),
            max_seq_length=16384,
            dtype=torch.bfloat16,
            load_in_4bit=True,
            local_files_only=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=TARGETS,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        frozen = sum(int(p.numel()) for _, p in model.named_parameters() if not p.requires_grad)
        report["trainable_tensors"] = len(trainable)
        report["frozen_parameter_count"] = frozen
        report["use_cache"] = bool(model.config.use_cache)
        report["after_load"] = snapshot(torch, 0, 0, "after_load")
        optimizer = AdamW8bit([p for _, p in trainable], lr=1e-4)
        model.train()
        candidate = ROOT / "experiments/EXP-20261110-005-blackwell-attention/config/candidate.py"
        import importlib.util

        spec = importlib.util.spec_from_file_location("cudnn_candidate", candidate)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with module.native_cudnn_attention():
            for length in LENGTHS:
                torch.cuda.reset_peak_memory_stats()
                started = time.time()
                ids = torch.randint(1, 1000, (1, length), device="cuda")
                try:
                    outputs = model(input_ids=ids, labels=ids)
                    loss = outputs.loss
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    row = snapshot(torch, length, time.time() - started, "step")
                    row["loss"] = float(loss.detach().float().cpu())
                    report["steps"].append(row)
                except RuntimeError as exc:
                    torch.cuda.synchronize()
                    row = snapshot(torch, length, time.time() - started, "oom")
                    row["error"] = repr(exc)
                    report["steps"].append(row)
                    report["notes"].append(f"stopped at length {length}")
                    break
                finally:
                    del ids
                    if "outputs" in locals():
                        del outputs
                    if "loss" in locals():
                        del loss
        report["after_steps_before_cache_release"] = snapshot(torch, 0, 0, "before_empty_cache")
        torch.cuda.empty_cache()
        gc.collect()
        report["after_one_empty_cache"] = snapshot(torch, 0, 0, "after_empty_cache")
        report["status"] = "PASS"
    except BaseException as exc:
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
        report["status"] = "FAIL"
        raise
    finally:
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
