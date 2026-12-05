"""Label joint social posts with the pinned instruction model. Does not train a persona adapter."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import keep_topic, words

EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
SYSTEM = (
    "Name the subject of the post in 3 to 6 words. "
    "Do not quote the post, do not state its conclusion, and do not add a second sentence."
)


def load_base():
    return AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def clean(text: str) -> str:
    line = (text or "").strip().splitlines()[0] if text and text.strip() else ""
    line = line.strip("\"'`*- ")
    line = line.split(":", 1)[-1] if line.lower().startswith("topic") else line
    return " ".join(line.split())


def main() -> None:
    labeled = set()
    existing = EXP / "raw/social_topics.jsonl"
    if existing.is_file():
        for line in existing.read_text(encoding="utf-8").splitlines():
            if line.strip():
                labeled.add(json.loads(line)["source_document_id"])
    done = {}
    destination = EXP / "raw/extracted_topics.jsonl"
    if destination.is_file():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["source_document_id"]] = row
    pending = []
    for line in PRIOR.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") != "persona" or row.get("medium") not in {"x", "linkedin"}:
            continue
        source_id = str(row.get("source_document_id"))
        if source_id in labeled or source_id in done:
            continue
        if len(words(row.get("output") or "")) < 8:
            done[source_id] = {"source_document_id": source_id, "medium": row["medium"], "kept": False, "reason": "insufficient_content"}
            continue
        pending.append(row)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(pending)
    pending = pending[:limit]
    print(json.dumps({"pending": len(pending), "already": len(done), "labeled": len(labeled), "limit": limit}), flush=True)
    if pending:
        tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
        model = load_base()
        model.eval()
        destination.parent.mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(pending, start=1):
            excerpt = " ".join((row["output"] or "").split()[:160])
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": excerpt},
            ]
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
            ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            encoded = {"input_ids": ids.to(model.device)}
            with torch.inference_mode():
                output = model.generate(**encoded, max_new_tokens=16, do_sample=False)
            topic = clean(tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True))
            kept, label = keep_topic(topic, row["output"], row["medium"])
            record = {
                "source_document_id": row["source_document_id"],
                "medium": row["medium"],
                "group_id": row.get("group_id"),
                "topic": topic,
                "overlap_class": label,
                "kept": kept,
                "output": row["output"],
                "provenance": "pinned instruction model greedy topic; not a persona draft",
            }
            done[str(row["source_document_id"])] = record
            with destination.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if index % 25 == 0 or index == len(pending):
                print(json.dumps({"index": index, "kept": kept, "topic": topic, "class": label}), flush=True)
    kept_rows = [row for row in done.values() if row.get("kept")]
    counts = Counter(row["medium"] for row in kept_rows)
    (EXP / "metrics/extracted_topics.json").write_text(json.dumps({
        "kept": len(kept_rows),
        "by_medium": dict(counts),
        "rejected": dict(Counter(row.get("overlap_class") or row.get("reason") for row in done.values() if not row.get("kept"))),
        "examples": [
            {"medium": row["medium"], "topic": row.get("topic"), "class": row.get("overlap_class"), "snippet": " ".join((row.get("output") or "").split()[:30])}
            for row in kept_rows[:12]
        ],
    }, indent=2), encoding="utf-8")
    print(json.dumps({"kept": len(kept_rows), "by_medium": dict(counts)}), flush=True)


if __name__ == "__main__":
    main()
