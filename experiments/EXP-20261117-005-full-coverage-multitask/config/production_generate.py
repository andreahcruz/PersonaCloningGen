"""Development-length drafts from the new adapter. Same questions, prompts, and seeds."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261117-001-production-inference/config"))

import budget_pilot as pilot  # noqa: E402

CELLS = (
    ("blog", "corpus_p90", 0, 1),
    ("linkedin", "corpus_p90", 1, 1),
    ("x", "corpus_p90", 2, 1),
    ("x", "october", 2, 0),
)


def main() -> None:
    from unsloth import FastLanguageModel

    training = json.loads((EXP / "metrics/training.json").read_text(encoding="utf-8"))
    if training.get("status") != "PASS":
        raise RuntimeError("training did not pass")
    final = Path(training["final_checkpoint"])
    if pilot.sha256_file(final / "adapter_model.safetensors") != training["final_adapter_sha256"]:
        raise RuntimeError("final adapter hash changed")
    if pilot.sha256_file(pilot.CHECKPOINT / "adapter_model.safetensors") != pilot.EXPECTED:
        raise RuntimeError("checkpoint 250 changed")
    gold = {json.loads(line)["topic"] for line in pilot.GOLD.read_text(encoding="utf-8").splitlines() if line.strip()}
    questions = [
        json.loads(line)
        for line in pilot.DEV.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["id"] in pilot.IDS
    ]
    questions.sort(key=lambda row: row["id"])
    if len(questions) != 4 or any(row["question"] in gold for row in questions):
        raise RuntimeError("development questions are not the locked slice")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(final),
        max_seq_length=pilot.WINDOW,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    out = EXP / "raw/production_pilot.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {
        (row["id"], row["medium"], row["preset"])
        for row in (json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip())
    } if out.is_file() else set()
    try:
        for topic_index, row in enumerate(questions):
            for medium, preset, medium_index, preset_index in CELLS:
                key = (row["id"], medium, preset)
                if key in done:
                    continue
                instruction = pilot.PROMPTS[medium].format(topic=row["question"])
                seed = 7100 + topic_index * 20 + medium_index * 2 + preset_index
                result = pilot.complete(model, tokenizer, instruction, seed, pilot.BUDGETS[preset][medium])
                record = {
                    "arm": "full_coverage",
                    "preset": preset,
                    "id": row["id"],
                    "medium": medium,
                    "topic": row["question"],
                    "instruction": instruction,
                    "max_new_tokens": pilot.BUDGETS[preset][medium],
                    "retrieval": False,
                    "seed": seed,
                    **result,
                }
                with out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(preset, row["id"], medium, result["stop_reason"], result.get("new_tokens") or result.get("generated_tokens"), flush=True)
    finally:
        del model
    if pilot.sha256_file(pilot.CHECKPOINT / "adapter_model.safetensors") != pilot.EXPECTED:
        raise RuntimeError("checkpoint 250 changed during generation")


if __name__ == "__main__":
    main()
