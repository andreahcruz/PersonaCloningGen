"""Freeze the 128 preference triples after rejection generation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
EXTRA = ROOT / "experiments/EXP-20261125-002-dpo-scale-32/raw/rejected_extra.jsonl"
CAMPAIGN = ROOT / "research_campaign"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def usable(text: str, chosen: str) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return "empty"
    words = stripped.split()
    if len(words) < 40:
        return "unusable_short"
    if not any(character.isalpha() for character in stripped):
        return "malformed"
    if " ".join(words) == " ".join(chosen.split()):
        return "duplicated_chosen"
    return ""


def main() -> None:
    selected = read_jsonl(EXP / "raw" / "selected_families.jsonl")
    generated = {row["id"]: row for row in read_jsonl(EXP / "raw" / "rejected_generated.jsonl")}
    reusable = {row["id"]: row for row in read_jsonl(PAIRS)}
    if EXTRA.exists():
        for row in read_jsonl(EXTRA):
            reusable.setdefault(row["id"], row)
    triples = []
    seen = set()
    reused_count = 0
    generated_count = 0
    for row in selected:
        if row["id"] in generated:
            source = generated[row["id"]]
            text = source["rejected"]
            origin = "generated"
            stop = source.get("stop_reason")
            generated_count += 1
        else:
            source = reusable[row["id"]]
            text = source["rejected"]
            origin = "reused_base"
            stop = "unavailable_for_reused_row"
            if isinstance(source.get("generated_tokens"), int):
                stop = "token_cap" if source["generated_tokens"] >= 768 else "end_of_turn"
            reused_count += 1
        problem = usable(text, row["chosen"])
        if problem:
            raise SystemExit(f"{row['id']} failed the quality check: {problem}")
        key = " ".join(text.split())
        if key in seen:
            raise SystemExit(f"{row['id']} duplicates another rejection")
        seen.add(key)
        triples.append({
            "id": row["id"], "group_id": row["group_id"], "title": row["title"],
            "prompt": row["prompt"], "chosen": row["chosen"], "rejected": text,
            "selection": row["selection"], "cell": row["cell"], "format": row["format"],
            "length_bin": row["length_bin"], "period_bin": row["period_bin"],
            "date": row["date"], "chosen_words": row["words"], "rejected_words": len(text.split()),
            "rejection_origin": origin, "rejection_stop_reason": stop,
            "in_checkpoint250_blog_sft": row["in_checkpoint250"],
        })
    if len(triples) != 128 or len({row["group_id"] for row in triples}) != 128:
        raise SystemExit("freeze did not produce 128 unique families")
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in triples)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    for path in (EXP / "raw" / "pairs.jsonl", CAMPAIGN / "DPO_SCALING_128_PAIRS.jsonl"):
        with path.open("w", encoding="utf-8") as handle:
            for row in triples:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "pairs": 128,
        "unique_families": 128,
        "sha256": digest,
        "reused_base_rejections": reused_count,
        "newly_generated_rejections": generated_count,
        "paths": [
            "experiments/EXP-20261127-005-dpo-scale-128/raw/pairs.jsonl",
            "research_campaign/DPO_SCALING_128_PAIRS.jsonl",
        ],
        "frozen_before_training": True,
    }
    text = json.dumps(manifest, indent=2) + "\n"
    (EXP / "metrics" / "dataset_manifest.json").write_text(text, encoding="utf-8")
    (CAMPAIGN / "DPO_SCALING_DATASET_MANIFEST.json").write_text(text, encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
