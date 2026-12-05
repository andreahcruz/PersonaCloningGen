"""Append resumable generation jobs. Does not generate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]


def job_key(row: dict) -> tuple:
    return (
        row["name"], row["template"], row["key"], row["seed"],
        row["temperature"], row["top_p"], row["repetition_penalty"], row.get("ceiling"),
    )


def main() -> None:
    stage = sys.argv[1]
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    candidates = json.loads((EXP / "config/candidates.json").read_text(encoding="utf-8"))
    panel = json.loads((EXP / "DEVELOPMENT_EVALUATION_PANEL.json").read_text(encoding="utf-8"))
    destination = EXP / "config/jobs.jsonl"
    existing = set()
    if destination.is_file():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.add(job_key(json.loads(line)))
    added = 0
    with destination.open("a", encoding="utf-8") as handle:
        for candidate in candidates:
            if stage not in candidate["stages"]:
                continue
            if only is not None and candidate["name"] not in only:
                continue
            templates = candidate["templates"].get(stage) or ["direct"]
            for item in panel["requests"]:
                if item["stage"] != stage:
                    continue
                for template in templates:
                    row = {
                        "name": candidate["name"],
                        "adapter": candidate["path"],
                        "template": template,
                        "stage": stage,
                        "key": item["key"],
                        "medium": item["medium"],
                        "seed": item["seed"],
                        "subject": item["subject"],
                        "topic_family": item["topic_family"],
                        "frequency": item["frequency"],
                        "breadth": item["breadth"],
                        "topic_groups": item["topic_groups"],
                        "instruction": item["instruction"],
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "repetition_penalty": 1.15,
                        "ceiling": None,
                    }
                    if job_key(row) in existing:
                        continue
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    existing.add(job_key(row))
                    added += 1
    print(json.dumps({"stage": stage, "added": added, "adapter_root": str(ROOT)}))


if __name__ == "__main__":
    main()
