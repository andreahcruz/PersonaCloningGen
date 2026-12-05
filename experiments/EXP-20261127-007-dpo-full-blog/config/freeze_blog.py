"""Freeze the full blog preference set after rejection generation."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
REUSE = [
    ROOT / "experiments/EXP-20261127-005-dpo-scale-128/raw/pairs.jsonl",
    ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl",
    ROOT / "experiments/EXP-20261125-002-dpo-scale-32/raw/rejected_extra.jsonl",
]
SEED = 2981577


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def usable(text: str, chosen: str) -> str:
    stripped = (text or "").strip()
    words = stripped.split()
    if len(words) < 40 or not any(character.isalpha() for character in stripped):
        return "unusable"
    if " ".join(words) == " ".join(chosen.split()):
        return "duplicated_chosen"
    return ""


def main() -> None:
    families = list(read_jsonl(EXP / "raw/families.jsonl"))
    generated = {row["id"]: row for row in read_jsonl(EXP / "raw/rejected_generated.jsonl")}
    reusable = {}
    for path in REUSE:
        if path.exists():
            for row in read_jsonl(path):
                if row.get("id") and row.get("rejected"):
                    reusable.setdefault(row["id"], row["rejected"])
    triples = []
    seen = set()
    origins = {"generated": 0, "reused_base": 0}
    stops = {}
    for row in families:
        if row["id"] in generated:
            source = generated[row["id"]]
            text = source["rejected"]
            origin = "generated"
            stop = source.get("stop_reason")
        else:
            text = reusable[row["id"]]
            origin = "reused_base"
            stop = "unavailable_for_reused_row"
        problem = usable(text, row["chosen"])
        if problem:
            raise SystemExit(f"{row['id']} {problem}")
        key = " ".join(text.split())
        if key in seen:
            raise SystemExit(f"{row['id']} duplicates another rejection")
        seen.add(key)
        origins[origin] += 1
        stops[stop] = stops.get(stop, 0) + 1
        triples.append({
            "id": row["id"], "group_id": row["group_id"], "title": row["title"],
            "prompt": row["prompt"], "chosen": row["chosen"], "rejected": text,
            "date": row["date"], "chosen_words": row["words"], "rejected_words": len(text.split()),
            "dear": row["dear"], "rejection_origin": origin, "rejection_stop_reason": stop,
        })
    if len(triples) != 1577 or len({row["group_id"] for row in triples}) != 1577:
        raise SystemExit(f"freeze produced {len(triples)} rows")
    digest = hashlib.sha256("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in triples).encode()).hexdigest()
    with (EXP / "raw/pairs.jsonl").open("w", encoding="utf-8") as handle:
        for row in triples:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    ids = [row["id"] for row in triples]
    pass1, pass2 = list(ids), list(ids)
    random.Random(SEED).shuffle(pass1)
    random.Random(SEED + 1).shuffle(pass2)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/pair_order.json").write_text(json.dumps({"pass_1": pass1, "pass_2": pass2}) + "\n", encoding="utf-8")
    manifest = {
        "pairs": 1577, "unique_families": 1577, "sha256": digest,
        "reused_base_rejections": origins["reused_base"], "newly_generated_rejections": origins["generated"],
        "stop_reasons": stops, "optimizer_steps_two_passes": 3154, "learning_rate": 5e-7,
    }
    text = json.dumps(manifest, indent=2) + "\n"
    (EXP / "metrics/dataset_manifest.json").write_text(text, encoding="utf-8")
    (ROOT / "research_campaign/DPO_FULL_BLOG_CORPUS_MANIFEST.json").write_text(text, encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
