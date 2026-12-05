"""Generate one frozen sample for checkpoint 250 and named adapter folders.

Usage: generate_suite.py validation checkpoint_250=path step-50=path
Does not score and does not read the other split.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261117-001-production-inference/config"))
from budget_pilot import WINDOW, complete  # noqa: E402

CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
EXPECTED_250 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    import gc

    import torch
    from unsloth import FastLanguageModel

    split = sys.argv[1]
    sample_path = EXP / f"FROZEN_{split.upper()}_SAMPLE.jsonl"
    out = EXP / "raw" / f"{split}_generations.jsonl"
    prompts = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({row["group_id"] for row in prompts}) != len(prompts):
        raise RuntimeError("sample families are not disjoint")
    arms = {}
    for item in sys.argv[2:]:
        name, folder = item.split("=", 1)
        arms[name] = Path(folder)
    if "checkpoint_250" in arms and sha256_file(arms["checkpoint_250"] / "adapter_model.safetensors") != EXPECTED_250:
        raise RuntimeError("checkpoint 250 changed")
    done = set()
    if out.is_file():
        done = {(json.loads(line)["arm"], json.loads(line)["prompt_id"]) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    for arm, folder in arms.items():
        weight = folder / "adapter_model.safetensors"
        digest = sha256_file(weight)
        pending = [row for row in prompts if (arm, row["prompt_id"]) not in done]
        if not pending:
            continue
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(folder),
            max_seq_length=WINDOW,
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,
        )
        FastLanguageModel.for_inference(model)
        with out.open("a", encoding="utf-8") as handle:
            for row in pending:
                generated = complete(model, tokenizer, row["instruction"], row["seed"], row["max_new_tokens"])
                record = {
                    "arm": arm,
                    "prompt_id": row["prompt_id"],
                    "source_id": row["id"],
                    "group_id": row["group_id"],
                    "stratum": row["stratum"],
                    "title": row["title"],
                    "seed": row["seed"],
                    "adapter_sha256": digest,
                    **generated,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(split, arm, row["prompt_id"], generated.get("stop_reason"), flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
