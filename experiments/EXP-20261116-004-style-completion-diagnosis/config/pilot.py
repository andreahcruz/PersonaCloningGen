"""Development-only inference pilot on checkpoint 250.

Four development questions, not the frozen 30-topic October panel.
Three locked variations: the one-line contract, one complete-post sentence,
and a LinkedIn token ceiling near the authentic median. No search.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP = Path(__file__).resolve().parents[1]
DEV = ROOT / "experiments/EXP-20261108-003-gold-exposure-review/raw/development_questions.jsonl"
GOLD = ROOT / "data/openai_ft/lemkin_gold_eval.jsonl"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    import gc
    from host_finetune.compare_adapters import MEDIUMS, _complete_once
    from unsloth import FastLanguageModel

    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED:
        raise RuntimeError("checkpoint 250 changed")
    gold_topics = {json.loads(line)["topic"] for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()}
    questions = [json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines() if line.strip()][:4]
    if any(row["question"] in gold_topics for row in questions):
        raise RuntimeError("development question collides with the frozen panel")
    ceilings = {item["medium"]: item["max_new_tokens"] for item in MEDIUMS}
    prompts = {item["medium"]: item["instruction"] for item in MEDIUMS}
    plan = []
    for topic_index, row in enumerate(questions):
        for medium in ("blog", "linkedin"):
            base = prompts[medium].format(topic=row["question"])
            plan.append({"condition": "baseline", "medium": medium, "instruction": base, "max_new_tokens": ceilings[medium], "topic_index": topic_index, "row": row})
            plan.append({
                "condition": "complete_sentence",
                "medium": medium,
                "instruction": base + "\n\nWrite the whole post and end on a complete sentence.",
                "max_new_tokens": ceilings[medium],
                "topic_index": topic_index,
                "row": row,
            })
        plan.append({
            "condition": "linkedin_authentic_ceiling",
            "medium": "linkedin",
            "instruction": prompts["linkedin"].format(topic=row["question"]),
            "max_new_tokens": 200,
            "topic_index": topic_index,
            "row": row,
        })
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(CHECKPOINT),
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    out = EXP / "raw/pilot.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = out.read_text(encoding="utf-8").count("\n") if out.is_file() else 0
    try:
        for index, item in enumerate(plan):
            if index < done:
                continue
            seed = 4200 + item["topic_index"] * 10 + {"blog": 1, "linkedin": 2}[item["medium"]] + {"baseline": 0, "complete_sentence": 3, "linkedin_authentic_ceiling": 6}[item["condition"]]
            result = _complete_once(model, tokenizer, item["instruction"], seed, item["max_new_tokens"], [], False)
            record = {
                "arm": "checkpoint_250_dev",
                "condition": item["condition"],
                "id": item["row"]["id"],
                "medium": item["medium"],
                "topic": item["row"]["question"],
                "instruction": item["instruction"],
                "max_new_tokens": item["max_new_tokens"],
                "retrieval": False,
                "answer": result["answer"],
                "stop_reason": result.get("stop_reason"),
                "early_eos": result.get("early_eos"),
                "seed": seed,
            }
            with out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(item["condition"], item["row"]["id"], item["medium"], result.get("stop_reason"), flush=True)
    finally:
        del model
        gc.collect()
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED:
        raise RuntimeError("checkpoint 250 changed during generation")


if __name__ == "__main__":
    main()
