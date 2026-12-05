"""Matched panel generation. Frozen budgets first, then the marked calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/openai_ft/lemkin_gold_eval.jsonl"
GOLD_SHA = "d7c4f997899e28f28eb3ea9aa3417857da6f0666acbf72fd8ac31422034e520e"
CHECKPOINT_250 = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
CHECKPOINT_250_SHA = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
CALIBRATION = {"blog": 2008, "linkedin": 551, "x": 91}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def design_adapter() -> Path:
    training = json.loads((EXP / "metrics/training.json").read_text(encoding="utf-8"))
    assert training["status"] == "PASS" and training["optimizer_steps"] == 164
    path = EXP / training["final_checkpoint"]
    assert sha256_file(path / "adapter_model.safetensors") == training["final_adapter_sha256"]
    return path


def frozen(adapter: Path) -> None:
    import host_finetune.compare_adapters as panel
    from host_finetune.compare_adapters import MEDIUMS, load_gold

    assert sha256_file(GOLD) == GOLD_SHA
    assert panel.MAX_SEQ_LENGTH == 2048
    journal = EXP / "raw/frozen_generations.jsonl"
    done = {(row["id"], row["medium"]) for row in read_jsonl(journal)}
    gold = load_gold()
    loaded = panel.load_generator(adapter, "4bit")
    model, tokenizer, _report = loaded
    try:
        for topic_index, row in enumerate(gold):
            for medium_index, medium in enumerate(MEDIUMS):
                if (row["id"], medium["medium"]) in done:
                    continue
                seed = 42 + topic_index * len(MEDIUMS) + medium_index
                instruction, _payload = panel.instruction_for_request(medium, row["topic"], None, None)
                first = panel._attach_numeric(
                    panel._complete_once(model, tokenizer, instruction, seed, medium["max_new_tokens"], [], False),
                    row["topic"], [], False,
                )
                traces = []
                panel._append_generation(traces, row, medium, instruction, None, first, None, False, {})
                trace = traces[0]
                trace["arm"] = "design_a"
                trace["budget"] = "october_frozen"
                append(journal, trace)
                print(f"frozen {row['id']} {medium['medium']} {first.get('stop_reason')}", flush=True)
    finally:
        del model
        del loaded


def calibration(which: str) -> None:
    import host_finetune.compare_adapters as panel
    from host_finetune.compare_adapters import MEDIUMS, load_gold

    assert sha256_file(GOLD) == GOLD_SHA
    assert sha256_file(CHECKPOINT_250 / "adapter_model.safetensors") == CHECKPOINT_250_SHA
    adapter = design_adapter() if which == "design_a" else CHECKPOINT_250
    journal = EXP / "raw/calibration_generations.jsonl"
    done = {(row["arm"], row["id"], row["medium"]) for row in read_jsonl(journal)}
    gold = load_gold()
    panel.MAX_SEQ_LENGTH = 4096
    loaded = panel.load_generator(adapter, "4bit")
    model, tokenizer, _report = loaded
    try:
        for topic_index, row in enumerate(gold):
            for medium_index, medium in enumerate(MEDIUMS):
                if medium["medium"] not in CALIBRATION:
                    continue
                if (which, row["id"], medium["medium"]) in done:
                    continue
                seed = 42 + topic_index * len(MEDIUMS) + medium_index
                instruction, _payload = panel.instruction_for_request(medium, row["topic"], None, None)
                started = time.perf_counter()
                first = panel._complete_once(
                    model, tokenizer, instruction, seed, CALIBRATION[medium["medium"]], [], False,
                )
                trace = {
                    "arm": which,
                    "budget": "production_calibration",
                    "id": row["id"],
                    "topic": row["topic"],
                    "medium": medium["medium"],
                    "instruction": instruction,
                    "seed": seed,
                    "max_new_tokens": CALIBRATION[medium["medium"]],
                    "max_seq_length": 4096,
                    "seconds": round(time.perf_counter() - started, 3),
                    **first,
                }
                append(journal, trace)
                print(f"calibration {which} {row['id']} {medium['medium']} {first.get('stop_reason')}", flush=True)
    finally:
        del model
        del loaded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["frozen", "calibration-design-a", "calibration-250"])
    args = parser.parse_args()
    if args.mode == "frozen":
        frozen(design_adapter())
    elif args.mode == "calibration-design-a":
        calibration("design_a")
    else:
        calibration("checkpoint_250")


if __name__ == "__main__":
    main()
