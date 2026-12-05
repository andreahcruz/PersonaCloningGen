"""Freeze two disjoint 12-article preference sources. Does not read development scores."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
DEV = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
HELD = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
SELECTED = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/selected.jsonl"
STOP = {"dear", "saastr", "and", "the", "for", "from", "with", "your", "you"}
TOKEN = re.compile(r"[a-z0-9]+")


def tokens(title: str) -> set[str]:
    return {token for token in TOKEN.findall(title.lower()) if len(token) > 2 and token not in STOP}


def dear(title: str) -> bool:
    return title.lower().startswith("dear saastr")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rank(target: dict, pool: list[dict]) -> list[dict]:
    band = max(100, 0.20 * target["words"])
    same = [row for row in pool if row["dear"] == target["dear"]]
    close = [row for row in same if abs(row["words"] - target["words"]) <= band]

    def key_close(row: dict) -> tuple:
        overlap = len(tokens(target["title"]) & tokens(row["title"]))
        return (-overlap, abs(row["words"] - target["words"]), row["order"])

    def key_far(row: dict) -> tuple:
        return (abs(row["words"] - target["words"]), row["order"])

    ordered = sorted(close or same, key=key_close if close else key_far)
    return ordered


def take(target: dict, pool: list[dict]) -> dict:
    choice = rank(target, pool)[0]
    pool.remove(choice)
    return choice


def main() -> None:
    original = read_jsonl(SELECTED)
    sequences = read_jsonl(SEQUENCES)
    by_id = {row["id"]: row for row in sequences}
    blocked_ids = {"blog:1", *(row["id"] for row in original)}
    blocked_groups = {by_id[row["id"]]["group_id"] for row in original}
    for path in (DEV, HELD):
        for row in read_jsonl(path):
            if row.get("id"):
                blocked_ids.add(row["id"])
            if row.get("group_id"):
                blocked_groups.add(row["group_id"])
    needed = {}
    meta = []
    order = 0
    for row in sequences:
        if row.get("split") != "train" or row.get("source") != "blog":
            continue
        if row["id"] in blocked_ids or row["group_id"] in blocked_groups:
            continue
        if "guest post" in (row.get("title") or "").lower():
            continue
        meta.append(row)
        needed[row["source_line"]] = row["id"]
        order += 1
    words = {}
    text = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                body = " ".join((json.loads(line).get("content") or "").split())
                words[index] = len(body.split())
                text[index] = body
    pool = []
    for index, row in enumerate(meta):
        count = words.get(row["source_line"], 0)
        if count < 120:
            continue
        body = text[row["source_line"]]
        pool.append({
            "id": row["id"],
            "group_id": row["group_id"],
            "title": row["title"],
            "source_line": row["source_line"],
            "words": count,
            "dear": dear(row["title"]),
            "order": index,
            "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "chosen": body,
        })
    targets = []
    for row in original:
        targets.append({
            "id": row["id"],
            "title": row["title"],
            "words": row["chosen_words"],
            "dear": dear(row["title"]),
        })
    dataset_a = [take(target, pool) for target in targets]
    dataset_b = [take(target, pool) for target in targets]
    used = {row["id"] for row in dataset_a + dataset_b}
    alternates = {"A": [], "B": []}
    alternate_rows = []
    for label, chosen in (("A", dataset_a), ("B", dataset_b)):
        for target, primary in zip(targets, chosen):
            options = [row for row in rank(target, pool) if row["id"] not in used][:2]
            alternates[label].append([row["id"] for row in options])
            alternate_rows.extend(options)
            used.update(row["id"] for row in options)
    def public(row: dict) -> dict:
        return {key: row[key] for key in ("id", "group_id", "title", "source_line", "words", "dear", "body_sha256")}
    frozen = {
        "rule": "title format, then title-token overlap inside the length band, else closest length; file order breaks ties",
        "original": targets,
        "dataset_a": [public(row) for row in dataset_a],
        "dataset_b": [public(row) for row in dataset_b],
        "alternates": alternates,
        "overlap_ab": sorted({row["id"] for row in dataset_a} & {row["id"] for row in dataset_b}),
        "overlap_original": sorted(({row["id"] for row in dataset_a} | {row["id"] for row in dataset_b}) & {row["id"] for row in original}),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    for name, rows in (("a", dataset_a), ("b", dataset_b)):
        path = EXP / "raw" / f"selected_{name}.jsonl"
        path.write_text("".join(json.dumps({
            "id": row["id"], "title": row["title"], "source_line": row["source_line"],
            "group_id": row["group_id"], "chosen": row["chosen"], "chosen_words": row["words"],
            "body_sha256": row["body_sha256"], "dear": row["dear"],
        }, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (EXP / "raw" / "alternate_sources.jsonl").write_text("".join(json.dumps({
        "id": row["id"], "title": row["title"], "source_line": row["source_line"],
        "group_id": row["group_id"], "chosen": row["chosen"], "chosen_words": row["words"],
        "body_sha256": row["body_sha256"], "dear": row["dear"],
    }, ensure_ascii=False) + "\n" for row in alternate_rows), encoding="utf-8")
    print("A", [row["id"] for row in dataset_a])
    print("B", [row["id"] for row in dataset_b])
    print("A_words", [row["words"] for row in dataset_a], "dear", sum(row["dear"] for row in dataset_a))
    print("B_words", [row["words"] for row in dataset_b], "dear", sum(row["dear"] for row in dataset_b))
    print("overlaps", frozen["overlap_ab"], frozen["overlap_original"])


if __name__ == "__main__":
    main()
