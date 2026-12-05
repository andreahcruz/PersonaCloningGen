"""Generate the topic-conditioned arm on the same one-line October panel. Checkpoint 250 is reused."""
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


def main() -> None:
    from host_finetune.compare_adapters import (
        MEDIUMS, _append_generation, _attach_numeric, _complete_once, instruction_for_request, load_gold,
    )
    from unsloth import FastLanguageModel

    assert sha256_file(GOLD) == GOLD_SHA
    assert sha256_file(CHECKPOINT) == EXPECTED
    training = json.loads((EXP / "metrics" / "training.json").read_text(encoding="utf-8"))
    if training.get("status") != "PASS":
        raise RuntimeError("training did not pass")
    final = Path(training["final_checkpoint"])
    if sha256_file(final / "adapter_model.safetensors") != training["final_adapter_sha256"]:
        raise RuntimeError("final adapter hash changed")
    gold = load_gold()
    done = {(row["id"], row["medium"]) for row in read_jsonl(JOURNAL)}
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(final),
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    try:
        for topic_index, row in enumerate(gold):
            for medium_index, medium in enumerate(MEDIUMS):
                if (row["id"], medium["medium"]) in done and any(
                    item.get("arm") == "full_coverage" and item.get("id") == row["id"] and item.get("medium") == medium["medium"]
                    for item in read_jsonl(JOURNAL)
                ):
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
                trace["arm"] = "full_coverage"
                trace["budget"] = "october_frozen"
                trace["retrieval"] = False
                JOURNAL.parent.mkdir(parents=True, exist_ok=True)
                with JOURNAL.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
                print(f"full_coverage {row['id']} {medium['medium']} {first.get('stop_reason')}", flush=True)
    finally:
        del model
        gc.collect()
    if sha256_file(CHECKPOINT) != EXPECTED:
        raise RuntimeError("checkpoint 250 changed during generation")


if __name__ == "__main__":
    main()
