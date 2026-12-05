"""Blind the saved confirmation and extra-seed social drafts. Does not regenerate."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261202-003-model-tournament"
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def main() -> None:
    found = dir_hash(PASS2)
    expected = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
    if found != expected:
        raise SystemExit(f"pass 2 hash changed: {found}")
    scored = {}
    for line in (PRIOR / "metrics/scored_generations.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        scored[(row["name"], row["stage"], row["key"])] = row
    rows = []
    for line in (PRIOR / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("template") != "direct":
            continue
        if row.get("name") not in {"dpo735", "pass2"}:
            continue
        if row.get("stage") not in {"confirmation", "extra_seed"}:
            continue
        if row.get("medium") not in {"x", "linkedin"}:
            continue
        rows.append(row)
    random.Random(2987501).shuffle(rows)
    key = []
    chunks = {"x": [], "linkedin": []}
    for index, row in enumerate(rows, start=1):
        code = f"R{index:02d}"
        metric = scored[(row["name"], row["stage"], row["key"])]
        key.append({
            "code": code,
            "name": row["name"],
            "stage": row["stage"],
            "key": row["key"],
            "medium": row["medium"],
            "seed": row["seed"],
            "topic_family": row.get("topic_family"),
            "frequency": row.get("frequency"),
            "finished": metric["finished"],
            "platform_ok": metric["platform_ok"],
            "lexical_topic_hit": metric["topic_hit"],
            "style": metric["style"],
            "reason": metric["reason"],
            "words": metric["words"],
            "characters": metric["characters"],
        })
        chunks[row["medium"]].append(
            f"## {code}\n\nRequest: {row['instruction']}\n\nDraft:\n\n{row.get('answer') or ''}\n"
        )
    (EXP / "config").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "config/social_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    (EXP / "metrics/social_x_blind.md").write_text("\n".join(chunks["x"]), encoding="utf-8")
    (EXP / "metrics/social_li_blind.md").write_text("\n".join(chunks["linkedin"]), encoding="utf-8")
    print(json.dumps({
        "pass2_hash": found,
        "drafts": len(rows),
        "x": len(chunks["x"]),
        "linkedin": len(chunks["linkedin"]),
        "x_chars": len("\n".join(chunks["x"])),
        "li_chars": len("\n".join(chunks["linkedin"])),
    }))


if __name__ == "__main__":
    main()
