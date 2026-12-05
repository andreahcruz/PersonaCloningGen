"""Read-only hardware, package, corpus, and index probe.

Does not load model weights and does not query retrieval.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
PY = sys.executable


def medium_of(row: dict) -> str:
    blob = " ".join(
        str(row.get(key) or "")
        for key in ("source_file", "source", "instruction", "title")
    ).casefold()
    if "linkedin" in blob:
        return "linkedin"
    if "twitter" in blob or "tweet" in blob or "/x/" in blob or "\\x\\" in blob:
        return "x"
    if "blog" in blob or "saastr" in blob:
        return "blog"
    return "unknown"


def percentiles(values: list[int]) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    def pick(q: float) -> int:
        index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
        return ordered[index]
    return {
        "n": len(ordered),
        "min": ordered[0],
        "p50": pick(0.50),
        "p90": pick(0.90),
        "p99": pick(0.99),
        "max": ordered[-1],
    }


def packages() -> dict:
    import importlib.metadata as metadata

    found = {}
    for name in (
        "torch", "transformers", "peft", "trl", "unsloth", "bitsandbytes",
        "accelerate", "datasets", "chromadb", "xformers", "huggingface_hub",
    ):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def nvidia() -> str:
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,compute_cap", "--format=csv"],
        text=True,
    )


def corpus() -> dict:
    counts = Counter()
    sources = Counter()
    token_values = {}
    char_values = {}
    shown = []
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            medium = medium_of(row)
            split = row.get("split")
            counts[(split, medium)] += 1
            source = str(row.get("source_file") or "")
            sources[source] += 1
            if split == "train" and medium != "unknown":
                token_values.setdefault(medium, []).append(int(row.get("tokens") or 0))
                char_values.setdefault(medium, []).append(len(row.get("body") or ""))
            if len(shown) < 6:
                shown.append({
                    "split": split,
                    "medium": medium,
                    "source_file": source,
                    "source": row.get("source"),
                    "tokens": row.get("tokens"),
                    "supervised_tokens": row.get("supervised_tokens"),
                    "title": (row.get("title") or "")[:160],
                    "instruction": (row.get("instruction") or "")[:200],
                    "group_id": row.get("group_id"),
                    "reasons": row.get("reasons"),
                })
    return {
        "rows_by_split_medium": {f"{split}|{medium}": count for (split, medium), count in sorted(counts.items())},
        "source_files": sources.most_common(40),
        "train_token_field": {medium: percentiles(values) for medium, values in token_values.items()},
        "train_body_chars": {medium: percentiles(values) for medium, values in char_values.items()},
        "samples": shown,
    }


def dir_summary(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "exists": False}
    files = 0
    nbytes = 0
    top = []
    if path.is_dir():
        for child in path.iterdir():
            if child.is_file():
                files += 1
                nbytes += child.stat().st_size
                top.append(child.name)
            elif child.is_dir():
                top.append(child.name + "/")
        return {"path": str(path), "exists": True, "top_entries": top[:40], "top_files": files, "top_bytes": nbytes}
    return {"path": str(path), "exists": True, "bytes": path.stat().st_size}


def main() -> None:
    import torch

    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    report = {
        "python": sys.version,
        "executable": PY,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": packages(),
        "torch_cuda": torch.version.cuda,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
        "sdpa": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        },
        "nvidia_smi": nvidia(),
        "corpus": corpus(),
        "paths": {
            "chroma": dir_summary(ROOT / "host_finetune/output/chroma_lemkin_train_only"),
            "lightrag": dir_summary(ROOT / "artifacts/lightrag/model_f/storage_expand_v1"),
            "lightrag_snapshot": dir_summary(ROOT / "artifacts/lightrag/model_f/storage_expand_v1_snapshot"),
            "persona": dir_summary(ROOT / "data/persona_profile.json"),
        },
        "hf_cache_llama32": [
            path.name
            for path in Path.home().joinpath(".cache/huggingface/hub").glob("models--*Llama-3.2*")
        ],
        "env_notes": [
            "bitsandbytes may skip C++ extensions when torch is older than 2.11; confirm during the 4-bit load.",
            "Unsloth reports FlashAttention 2 as broken on this install and selects Xformers.",
            "Prior runs on this GPU recorded math SDPA ahead of cuDNN and no Flash kernel for sm_120.",
        ],
    }
    destination = EXP / "metrics/probe.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "wrote": str(destination),
        "packages": report["packages"],
        "bf16": report["bf16_supported"],
        "gpu": report["gpu_name"],
        "corpus_keys": report["corpus"]["rows_by_split_medium"],
        "token_field": report["corpus"]["train_token_field"],
    }, indent=2))


if __name__ == "__main__":
    main()
