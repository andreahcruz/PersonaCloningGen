"""Checkpoint 250 generation for one topic and one format.

The adapter directory is loaded directly. This does not call Ollama.
Original and cleaned text are both written to the log.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from budget_pilot import BUDGETS, CHECKPOINT, EXPECTED, PROMPTS, WINDOW, complete, sha256_file
from sentence_trim import trim_unfinished

CLEANUP_FOR_LENGTH_STOPS = True


def generate_one(topic: str, medium: str, preset: str, context: str, seed: int, cleanup: bool) -> dict:
    import gc
    from unsloth import FastLanguageModel

    if medium not in PROMPTS or preset not in BUDGETS:
        raise SystemExit("format must be blog, linkedin, or x; preset must be october or corpus_p90")
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED:
        raise SystemExit("checkpoint 250 changed")
    instruction = PROMPTS[medium].format(topic=topic)
    if context.strip():
        instruction = f"{instruction}\n\nContext:\n{context.strip()}"
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(CHECKPOINT),
        max_seq_length=WINDOW,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    if not getattr(model, "peft_config", None):
        raise SystemExit("checkpoint 250 adapter was not loaded")
    try:
        result = complete(model, tokenizer, instruction, seed, BUDGETS[preset][medium])
    finally:
        del model
        gc.collect()
    cleaned = trim_unfinished(result["answer"], result["stop_reason"]) if cleanup else {
        "text": result["answer"], "trimmed": False, "reason": "cleanup_disabled", "kept_ratio": 1.0, "plausible_ending": None,
    }
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED:
        raise SystemExit("checkpoint 250 changed during generation")
    return {
        "adapter": str(CHECKPOINT),
        "adapter_sha256": EXPECTED,
        "backend": "checkpoint_250_adapter",
        "topic": topic,
        "medium": medium,
        "preset": preset,
        "max_new_tokens": BUDGETS[preset][medium],
        "retrieval": False,
        "instruction": instruction,
        "seed": seed,
        "original_answer": result["answer"],
        "answer": cleaned["text"],
        "cleanup": cleaned,
        **{key: result[key] for key in result if key != "answer"},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True)
    parser.add_argument("--format", required=True, choices=sorted(PROMPTS))
    parser.add_argument("--context", default="")
    parser.add_argument("--preset", default="production", choices=sorted(BUDGETS))
    parser.add_argument("--seed", type=int, default=250)
    parser.add_argument("--cleanup", action=argparse.BooleanOptionalAction, default=CLEANUP_FOR_LENGTH_STOPS)
    args = parser.parse_args()
    record = generate_one(args.topic, args.format, args.preset, args.context, args.seed, args.cleanup)
    log = EXP / "raw/inference_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(record["answer"])
    print(json.dumps({key: record[key] for key in ("medium", "preset", "stop_reason", "cleanup", "seconds")}, indent=2))


if __name__ == "__main__":
    main()
