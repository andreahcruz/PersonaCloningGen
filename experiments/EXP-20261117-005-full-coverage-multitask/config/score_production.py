"""Compare development-length drafts with the saved checkpoint-250 pilot. Not an October rescore."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261117-001-production-inference"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PRIOR / "config"))

from score_budget import mean, repetition, topic_overlap  # noqa: E402
from sentence_trim import plausible_ending, trim_unfinished  # noqa: E402


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    from host_finetune.relabel_continuations import sentence_final
    from host_finetune.rescore_unified import base_controls
    from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl
    from host_finetune.unified_eval import build_reference_pack
    from host_finetune.voice_distance import style_distance

    fresh = load(EXP / "raw/production_pilot.jsonl")
    if len(fresh) != 16:
        raise RuntimeError(f"expected 16 drafts, found {len(fresh)}")
    prior = {
        (row["preset"], row["medium"], row["id"]): row
        for row in load(PRIOR / "raw/budget_pilot.jsonl")
        if row.get("arm") == "checkpoint_250"
    }
    pack = build_reference_pack(
        load_jsonl(DEFAULT_DATASET), load_jsonl(DEFAULT_ASSIGNMENTS), load_jsonl(DEFAULT_GOLD_DISPOSITIONS), base_controls()
    )
    groups = defaultdict(list)
    paired = []
    for row in fresh:
        profile = ((pack.get("media") or {}).get(row["medium"]) or {}).get("style_profile") or {}
        answer = row.get("answer") or ""
        cleaned = trim_unfinished(answer, row.get("stop_reason") or "")
        item = {
            "preset": row["preset"],
            "id": row["id"],
            "medium": row["medium"],
            "stop_reason": row.get("stop_reason"),
            "generated_tokens": row.get("generated_tokens_including_stop"),
            "words": len(answer.split()),
            "sentence_final": bool(sentence_final(answer)),
            "plausible_ending": bool(plausible_ending(answer)),
            "style_distance": style_distance(answer, profile),
            "repetition": repetition(answer),
            "topic_overlap": topic_overlap(row["topic"], answer),
            "trim_would_apply": bool(cleaned["trimmed"]),
        }
        old = prior[(row["preset"], row["medium"], row["id"])]
        old_answer = old.get("answer") or ""
        item["checkpoint_250_style"] = style_distance(old_answer, profile)
        item["style_minus_checkpoint_250"] = item["style_distance"] - item["checkpoint_250_style"]
        item["checkpoint_250_stop"] = old.get("stop_reason")
        groups[(row["preset"], row["medium"])].append(item)
        paired.append(item)
    summary = {}
    for key, items in sorted(groups.items()):
        summary[f"{key[0]}:{key[1]}"] = {
            "n": len(items),
            "eos_rate": mean(item["stop_reason"] == "eos" for item in items),
            "checkpoint_250_eos_rate": mean(item["checkpoint_250_stop"] == "eos" for item in items),
            "sentence_final_rate": mean(item["sentence_final"] for item in items),
            "plausible_ending_rate": mean(item["plausible_ending"] for item in items),
            "mean_style_distance": mean(item["style_distance"] for item in items),
            "mean_style_minus_checkpoint_250": mean(item["style_minus_checkpoint_250"] for item in items),
            "mean_words": mean(item["words"] for item in items),
            "mean_tokens": mean(item["generated_tokens"] for item in items),
            "mean_repetition": mean(item["repetition"] for item in items),
            "mean_topic_overlap": mean(item["topic_overlap"] for item in items),
            "trim_applied": sum(item["trim_would_apply"] for item in items),
        }
    payload = {
        "summary": summary,
        "rows": paired,
        "limits": "Four development questions. Style distance is the existing voice metric. This is not an October rescore.",
    }
    (EXP / "metrics/production_length.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
