"""Apply the fragment trim to saved checkpoint-250 development drafts.

Reads the EXP-004 pilot. Does not write back to it and does not read the
frozen October panel.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/EXP-20261116-004-style-completion-diagnosis/raw/pilot.jsonl"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sentence_trim import trim_unfinished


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


def main() -> None:
    from host_finetune.relabel_continuations import sentence_final
    from host_finetune.rescore_unified import base_controls
    from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl
    from host_finetune.unified_eval import build_reference_pack
    from host_finetune.voice_distance import style_distance

    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in rows if row.get("condition") == "baseline" and row.get("arm") == "checkpoint_250_dev"]
    if len(rows) < 8:
        raise RuntimeError(f"expected the saved baseline drafts, found {len(rows)}")
    pack = build_reference_pack(
        load_jsonl(DEFAULT_DATASET), load_jsonl(DEFAULT_ASSIGNMENTS), load_jsonl(DEFAULT_GOLD_DISPOSITIONS), base_controls()
    )
    scored = []
    for row in rows:
        profile = ((pack.get("media") or {}).get(row["medium"]) or {}).get("style_profile") or {}
        original = row.get("answer") or ""
        result = trim_unfinished(original, row.get("stop_reason") or "")
        trimmed = result["text"]
        scored.append({
            "id": row["id"],
            "medium": row["medium"],
            "stop_reason": row.get("stop_reason"),
            "original": original,
            "trimmed_text": trimmed,
            "trim": {key: result[key] for key in ("trimmed", "reason", "kept_ratio", "plausible_ending")},
            "original_words": len(original.split()),
            "trimmed_words": len(trimmed.split()),
            "original_sentence_final": sentence_final(original),
            "trimmed_sentence_final": sentence_final(trimmed),
            "original_style_distance": style_distance(original, profile),
            "trimmed_style_distance": style_distance(trimmed, profile),
            "original_repetition": round(repetition(original), 4),
            "trimmed_repetition": round(repetition(trimmed), 4),
        })
    changed = [row for row in scored if row["trim"]["trimmed"]]
    def mean(values):
        values = [value for value in values if value is not None]
        return None if not values else sum(values) / len(values)
    summary = {
        "n": len(scored),
        "trimmed": len(changed),
        "eos_unchanged": sum(row["trim"]["reason"] == "eos_unchanged" for row in scored),
        "sentence_final_before": mean(row["original_sentence_final"] for row in scored),
        "sentence_final_after": mean(row["trimmed_sentence_final"] for row in scored),
        "style_before": mean(row["original_style_distance"] for row in scored),
        "style_after": mean(row["trimmed_style_distance"] for row in scored),
        "style_delta_on_trimmed": mean(
            (row["trimmed_style_distance"] - row["original_style_distance"])
            for row in changed
            if row["original_style_distance"] is not None and row["trimmed_style_distance"] is not None
        ),
        "mean_words_before": mean(row["original_words"] for row in scored),
        "mean_words_after": mean(row["trimmed_words"] for row in scored),
        "plausible_after": mean(row["trim"]["plausible_ending"] for row in scored),
        "note": "A higher sentence-final rate after trimming is the mechanical effect of deleting an unfinished tail. It is not evidence of a more complete narrative.",
    }
    out = EXP / "metrics/trim.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": scored}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
