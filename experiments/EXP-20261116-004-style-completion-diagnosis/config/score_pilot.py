"""Score the development pilot with the existing style distance and completion gate."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP = Path(__file__).resolve().parents[1]


def main() -> None:
    from host_finetune.relabel_continuations import sentence_final
    from host_finetune.rescore_unified import base_controls
    from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl
    from host_finetune.unified_eval import build_reference_pack
    from host_finetune.voice_distance import style_distance

    rows = [json.loads(line) for line in (EXP / "raw/pilot.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    pack = build_reference_pack(load_jsonl(DEFAULT_DATASET), load_jsonl(DEFAULT_ASSIGNMENTS), load_jsonl(DEFAULT_GOLD_DISPOSITIONS), base_controls())
    scored = []
    for row in rows:
        profile = ((pack.get("media") or {}).get(row["medium"]) or {}).get("style_profile") or {}
        answer = row.get("answer") or ""
        distance = style_distance(answer, profile)
        scored.append({
            **{key: row[key] for key in ("condition", "id", "medium", "stop_reason", "max_new_tokens")},
            "words": len(answer.split()),
            "sentence_final": sentence_final(answer),
            "style_distance": distance,
        })
    groups = defaultdict(list)
    for row in scored:
        groups[(row["condition"], row["medium"])].append(row)
    summary = {}
    for key, items in groups.items():
        distances = [item["style_distance"] for item in items if item["style_distance"] is not None]
        summary[f"{key[0]}:{key[1]}"] = {
            "n": len(items),
            "mean_style_distance": None if not distances else sum(distances) / len(distances),
            "completion_rate": sum(item["sentence_final"] for item in items) / len(items),
            "mean_words": sum(item["words"] for item in items) / len(items),
            "stops": {reason: sum(item["stop_reason"] == reason for item in items) for reason in ("eos", "length")},
        }
    (EXP / "metrics/pilot.json").write_text(json.dumps({"summary": summary, "rows": scored}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
