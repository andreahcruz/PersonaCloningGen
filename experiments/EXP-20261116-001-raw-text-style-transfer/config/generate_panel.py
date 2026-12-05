"""One-line October panel for the transferred style adapter and the unmodified instruct model.

Checkpoint 250 is not regenerated. Retrieval stays off.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/openai_ft/lemkin_gold_eval.jsonl"
GOLD_SHA = "d7c4f997899e28f28eb3ea9aa3417857da6f0666acbf72fd8ac31422034e520e"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
JOURNAL = EXP / "raw" / "generations.jsonl"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append(row: dict) -> None:
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    with JOURNAL.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def generate(arm: str, model, tokenizer, gold, done: set[tuple]) -> None:
    from host_finetune.compare_adapters import MEDIUMS, _append_generation, _attach_numeric, _complete_once, instruction_for_request

    for topic_index, row in enumerate(gold):
        for medium_index, medium in enumerate(MEDIUMS):
            key = (arm, row["id"], medium["medium"])
            if key in done:
                continue
            seed = 42 + topic_index * len(MEDIUMS) + medium_index
            instruction, _payload = instruction_for_request(medium, row["topic"], None, None)
            started = time.perf_counter()
            first = _attach_numeric(
                _complete_once(model, tokenizer, instruction, seed, medium["max_new_tokens"], [], False),
                row["topic"], [], False,
            )
            traces = []
            _append_generation(traces, row, medium, instruction, None, first, None, False, {"latency_seconds": round(time.perf_counter() - started, 3)})
            trace = traces[0]
            trace["arm"] = arm
            trace["budget"] = "october_frozen"
            trace["retrieval"] = False
            append(trace)
            done.add(key)
            print(f"{arm} {row['id']} {medium['medium']} {first.get('stop_reason')}", flush=True)


def load_style():
    from unsloth import FastLanguageModel

    adapter = EXP / "transfer"
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if Path(config["base_model_name_or_path"]) != PINNED:
        raise RuntimeError("transfer adapter is not aimed at the pinned instruct model")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter),
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def load_baseline():
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(PINNED),
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
        use_exact_model_name=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def main() -> None:
    from host_finetune.compare_adapters import MEDIUMS, load_gold

    assert sha256_file(GOLD) == GOLD_SHA
    assert sha256_file(CHECKPOINT) == EXPECTED
    gold = load_gold()
    assert len(gold) == 30
    done = {(row["arm"], row["id"], row["medium"]) for row in read_jsonl(JOURNAL)}
    for arm, loader in (("baseline", load_baseline), ("style", load_style)):
        if sum(1 for item in done if item[0] == arm) >= len(gold) * len(MEDIUMS):
            print(arm, "already complete", flush=True)
            continue
        model, tokenizer = loader()
        try:
            generate(arm, model, tokenizer, gold, done)
        finally:
            del model
            del tokenizer
            gc.collect()
            import torch
            torch.cuda.empty_cache()
    if sha256_file(CHECKPOINT) != EXPECTED:
        raise RuntimeError("checkpoint 250 changed during generation")
    print("generation complete", flush=True)


if __name__ == "__main__":
    main()
