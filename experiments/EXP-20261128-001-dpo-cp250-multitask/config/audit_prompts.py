"""Measure prompt sizes and development overlap. Does not print response text."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
SFT = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
MARKER = "Previous section ending: "


def main() -> None:
    rows = [json.loads(line) for line in SFT.read_text(encoding="utf-8").splitlines() if line.strip()][:4000]
    held = set()
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        topic = json.loads(line)
        if topic.get("stage") in {"development", "confirmation"}:
            held.add(topic.get("group_id"))
            held.add(topic.get("id"))
    overlap = Counter()
    marker_missing = 0
    leak = 0
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    lengths = defaultdict(list)
    families = set()
    for row in rows:
        families.add(row.get("group_id"))
        if row.get("group_id") in held or row.get("id") in held or row.get("source_document_id") in held:
            overlap[f"{row.get('source')}|{row.get('task')}"] += 1
        instruction = row.get("instruction") or ""
        output = row.get("output") or ""
        if row.get("task") == "continuation":
            if MARKER not in instruction:
                marker_missing += 1
            context = instruction.split(MARKER, 1)[-1]
            words = output.split()[:12]
            if len(words) >= 8 and " ".join(words).casefold() in instruction.casefold():
                leak += 1
            if output and output in instruction:
                leak += 1
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True)
        lengths[f"{row.get('source')}|{row.get('task')}"].append(len(tokenizer(prompt, add_special_tokens=False)["input_ids"]))
    summary = {}
    for key, values in lengths.items():
        ordered = sorted(values)
        summary[key] = {"n": len(ordered), "min": ordered[0], "median": ordered[len(ordered) // 2], "p90": ordered[int(0.9 * (len(ordered) - 1))], "max": ordered[-1]}
    print(json.dumps({
        "unique_families": len(families),
        "development_or_confirmation_overlap": dict(overlap),
        "continuation_marker_missing": marker_missing,
        "continuation_target_prefix_in_prompt": leak,
        "prompt_tokens": summary,
    }, indent=2))


if __name__ == "__main__":
    main()
