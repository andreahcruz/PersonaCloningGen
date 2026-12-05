"""Build frozen diagnostic texts before the judge runs. No model calls."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
PAIRS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    blocked_ids = {row["id"] for row in read_jsonl(PAIRS)}
    blocked_groups = set()
    for row in read_jsonl(TOPICS):
        if row.get("stage") == "confirmation":
            continue
        if row.get("stage") == "development":
            blocked_ids.add(row["id"])
            blocked_groups.add(row.get("group_id"))
    ledger = {
        row["id"]: row for row in read_jsonl(LEDGER)
        if row.get("source") == "blog" and row.get("disposition") == "admitted" and row.get("split") == "train"
    }
    for row in ledger.values():
        if row["id"] in blocked_ids:
            blocked_groups.add(row["group_id"])
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    chosen = []
    seen_groups = set()
    for row in ledger.values():
        if row["id"] in blocked_ids or row["group_id"] in blocked_groups or row["group_id"] in seen_groups:
            continue
        text = (cleaned[row["source_line"]].get("content") or "").strip()
        if len(text.split()) < 180:
            continue
        chosen.append((row, text))
        seen_groups.add(row["group_id"])
        if len(chosen) == 4:
            break
    if len(chosen) < 4:
        raise SystemExit(f"found {len(chosen)} diagnostic families")
    examples = []

    def add(row, text, kind, expect_unfinished: bool, expect_redundant: bool, expect_incoherent: bool) -> None:
        examples.append({
            "diagnostic_id": f"{row['id']}:{kind}",
            "source_id": row["id"],
            "group_id": row["group_id"],
            "kind": kind,
            "text": text,
            "title": row["title"],
            "expect_unfinished": expect_unfinished,
            "expect_redundant": expect_redundant,
            "expect_incoherent": expect_incoherent,
        })

    article, body = chosen[0]
    words = body.split()
    add(article, " ".join(words[-220:]), "authentic_ending_excerpt", False, False, False)
    add(article, "Worth sitting with.", "intentional_fragment", False, False, False)
    add(article, "The practical answer is the one founders skip —", "legitimate_unconventional_ending", False, False, False)

    article, body = chosen[1]
    words = body.split()
    cut = " ".join(words[:220])
    cut = cut.rsplit(" ", 1)[0] + " and the"
    add(article, cut, "clearly_interrupted_sentence", True, False, False)

    article, body = chosen[2]
    sentences = [part.strip() for part in body.replace("?", ".").replace("!", ".").split(".") if part.strip()]
    if len(sentences) < 8:
        raise SystemExit("argument example is too short")
    interrupted = ". ".join(sentences[:5]) + ". The harder question is whether the team should change the plan at all"
    add(article, interrupted, "interrupted_argument", True, False, False)

    article, body = chosen[3]
    words = body.split()
    base = " ".join(words[:240])
    add(article, base + " And as I said above, the same point is worth repeating again. The same point is worth repeating again.", "redundant_continuation", False, True, False)
    add(article, base + " None of that is true, and the opposite recommendation is the only one that works.", "contradictory_passage", False, False, True)
    repeated = examples[:4]
    for item in repeated:
        copy = dict(item)
        copy["diagnostic_id"] = item["diagnostic_id"] + ":repeat"
        copy["consistency_repeat"] = True
        examples.append(copy)
    for item in examples:
        item["consistency_repeat"] = item.get("consistency_repeat", False)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "diagnostic_examples.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples), encoding="utf-8",
    )
    print("diagnostics", len(examples), "families", [row["id"] for row, _ in chosen], flush=True)


if __name__ == "__main__":
    main()
