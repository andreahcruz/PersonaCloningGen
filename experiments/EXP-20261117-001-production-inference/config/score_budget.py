"""Score the development budget pilot. This is not an October panel rescore."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sentence_trim import plausible_ending, trim_unfinished

NUMBER_RE = re.compile(r"\$[\d,]+|\b\d+(?:\.\d+)?%|\b\d{2,}\b")


def repetition(text: str) -> float:
    words = (text or "").lower().split()
    if len(words) < 24:
        return 0.0
    grams = [" ".join(words[index:index + 8]) for index in range(len(words) - 7)]
    counts: dict[str, int] = {}
    for gram in grams:
        counts[gram] = counts.get(gram, 0) + 1
    extra = sum(count - 1 for count in counts.values() if count > 1)
    return extra / len(grams)


def topic_overlap(topic: str, answer: str) -> float:
    words = {word.lower() for word in re.findall(r"[A-Za-z]{5,}", topic)}
    if not words:
        return 0.0
    body = (answer or "").lower()
    return sum(word in body for word in words) / len(words)


def mean(values) -> float | None:
    values = [value for value in values if value is not None]
    return None if not values else sum(values) / len(values)


def main() -> None:
    from host_finetune.relabel_continuations import sentence_final
    from host_finetune.rescore_unified import base_controls
    from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl
    from host_finetune.unified_eval import build_reference_pack
    from host_finetune.voice_distance import style_distance

    rows = [json.loads(line) for line in (EXP / "raw/budget_pilot.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 24:
        raise RuntimeError(f"expected 24 development generations, found {len(rows)}")
    pack = build_reference_pack(
        load_jsonl(DEFAULT_DATASET), load_jsonl(DEFAULT_ASSIGNMENTS), load_jsonl(DEFAULT_GOLD_DISPOSITIONS), base_controls()
    )
    scored = []
    for row in rows:
        profile = ((pack.get("media") or {}).get(row["medium"]) or {}).get("style_profile") or {}
        answer = row.get("answer") or ""
        cleaned = trim_unfinished(answer, row.get("stop_reason") or "")
        scored.append({
            "preset": row["preset"],
            "id": row["id"],
            "medium": row["medium"],
            "stop_reason": row.get("stop_reason"),
            "generated_tokens": row.get("generated_tokens_including_stop"),
            "max_new_tokens": row["max_new_tokens"],
            "seconds": row.get("seconds"),
            "words": len(answer.split()),
            "sentence_final": sentence_final(answer),
            "plausible_ending": plausible_ending(answer),
            "style_distance": style_distance(answer, profile),
            "repetition": round(repetition(answer), 4),
            "topic_overlap": round(topic_overlap(row["topic"], answer), 3),
            "unverified_specifics": len(NUMBER_RE.findall(answer)),
            "trim_would_apply": cleaned["trimmed"],
            "trimmed_sentence_final": sentence_final(cleaned["text"]),
            "trimmed_style_distance": style_distance(cleaned["text"], profile),
        })
    groups = defaultdict(list)
    for row in scored:
        groups[(row["preset"], row["medium"])].append(row)
    summary = {}
    for key, items in sorted(groups.items()):
        summary[f"{key[0]}:{key[1]}"] = {
            "n": len(items),
            "eos_rate": mean(item["stop_reason"] == "eos" for item in items),
            "length_rate": mean(item["stop_reason"] == "length" for item in items),
            "sentence_final_rate": mean(item["sentence_final"] for item in items),
            "plausible_ending_rate": mean(item["plausible_ending"] for item in items),
            "mean_style_distance": mean(item["style_distance"] for item in items),
            "mean_words": mean(item["words"] for item in items),
            "mean_tokens": mean(item["generated_tokens"] for item in items),
            "mean_repetition": mean(item["repetition"] for item in items),
            "mean_topic_overlap": mean(item["topic_overlap"] for item in items),
            "mean_unverified_specifics": mean(item["unverified_specifics"] for item in items),
            "mean_seconds": mean(item["seconds"] for item in items),
            "trim_applied": sum(item["trim_would_apply"] for item in items),
            "sentence_final_after_trim": mean(item["trimmed_sentence_final"] for item in items),
            "style_after_trim": mean(item["trimmed_style_distance"] for item in items),
        }
    payload = {
        "summary": summary,
        "rows": scored,
        "limits": {
            "topic_overlap": "Share of question words of five or more letters that appear in the draft. Not the October task-adherence score.",
            "unverified_specifics": "Counts of numbers, percents, and dollar amounts. These are not fact-checked.",
            "style_distance": "Existing voice distance. Not a new author-style metric.",
        },
    }
    (EXP / "metrics/budget.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
