"""Build a small blinded mix of historical and new drafts.

The packet has opaque ids. It does not name the arm or the expected code.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP, HIST, load_jsonl  # noqa: E402


def main() -> None:
    random.seed(298735)
    hybrid = [row for row in load_jsonl(EXP / "raw/generations.jsonl") if row.get("medium") in {"blog", "linkedin", "x"}]
    historical = [
        row for row in load_jsonl(HIST / "raw/generations.jsonl")
        if row.get("adapter") == "dpo735" and row.get("arm") == "C"
    ]
    packet = []
    index = 1
    for medium in ("x", "linkedin", "blog"):
        new_rows = sorted((row for row in hybrid if row["medium"] == medium), key=lambda row: row["key"])
        old_rows = sorted((row for row in historical if row["medium"] == medium), key=lambda row: row["key"])
        chosen_new = random.sample(new_rows, 2)
        chosen_old = random.sample(old_rows, 2)
        for origin, row in (("new", chosen) for chosen in chosen_new):
            packet.append({
                "packet_id": f"P{index:02d}",
                "medium": medium,
                "prompt": row.get("prompt"),
                "text": row.get("text") or row.get("answer"),
                "origin_key": row["key"],
                "origin": origin,
            })
            index += 1
        for row in chosen_old:
            packet.append({
                "packet_id": f"P{index:02d}",
                "medium": medium,
                "prompt": row.get("prompt"),
                "text": row.get("answer") or row.get("text"),
                "origin_key": row["key"],
                "origin": "historical",
            })
            index += 1
    random.shuffle(packet)
    blind = [{"packet_id": row["packet_id"], "medium": row["medium"], "prompt": row["prompt"], "text": row["text"]} for row in packet]
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw/consistency_packet_blind.json").write_text(json.dumps(blind, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP / "raw/consistency_packet_key.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"packet": len(packet), "ids": [row["packet_id"] for row in blind]}))


if __name__ == "__main__":
    main()
