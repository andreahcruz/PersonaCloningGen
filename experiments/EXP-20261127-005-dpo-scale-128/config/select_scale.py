"""Draw the nested 128-pair family sample. No generation and no training."""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
SFT = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
PAIRS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
EXTRA = ROOT / "experiments/EXP-20261125-002-dpo-scale-32/raw/rejected_extra.jsonl"
SEED = 298128
ORDER = [
    "blog:3", "blog:236", "blog:460", "blog:679", "blog:929", "blog:1198",
    "blog:1565", "blog:1842", "blog:2189", "blog:2527", "blog:2850", "blog:3146",
]
INSTRUCTION = "Write a blog post in the style of Jason Lemkin about: {title}"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def tertile_edges(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    last = len(ordered) - 1
    return ordered[last // 3], ordered[(2 * last) // 3]


def bucket(value: float, low: float, high: float) -> str:
    if value <= low:
        return "low"
    if value <= high:
        return "mid"
    return "high"


def allocate(counts: dict[str, int], seats: int, caps: dict[str, int] | None = None) -> dict[str, int]:
    total = sum(counts.values())
    raw = {key: seats * count / total for key, count in counts.items()}
    quota = {key: int(raw[key]) for key in counts}
    if caps:
        for key in quota:
            quota[key] = min(quota[key], caps[key], counts[key])
    left = seats - sum(quota.values())
    fraction = sorted(counts, key=lambda key: (raw[key] - int(raw[key]), key), reverse=True)
    guard = 0
    while left > 0 and guard < seats * 3:
        guard += 1
        moved = False
        for key in fraction:
            room = counts[key] - quota[key]
            if caps:
                room = min(room, caps[key] - quota[key])
            if room > 0:
                quota[key] += 1
                left -= 1
                moved = True
                if left == 0:
                    break
        if not moved:
            raise SystemExit("allocation ran out of room")
    if sum(quota.values()) != seats:
        raise SystemExit("allocation missed the seat count")
    return quota


def shares(rows: list[dict], key: str) -> dict[str, float]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row[key]] = counts.get(row[key], 0) + 1
    return {name: round(count / len(rows), 4) for name, count in sorted(counts.items())}


def main() -> None:
    if not (ROOT / "research_campaign/DPO_SCALING_128_PROTOCOL.md").exists():
        raise SystemExit("protocol missing")
    held_groups, held_ids = set(), set()
    for row in read_jsonl(TOPICS):
        if row.get("stage") in {"development", "confirmation"}:
            held_groups.add(row.get("group_id"))
            held_ids.add(row.get("id"))
    sft_ids = set()
    for row in read_jsonl(SFT):
        if row.get("source") == "blog" and row.get("admission") == "admitted":
            sft_ids.add(row.get("source_document_id"))
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    train = []
    for row in read_jsonl(LEDGER):
        if row.get("source") == "blog" and row.get("disposition") == "admitted" and row.get("split") == "train" and (row.get("title") or "").strip():
            train.append(row)
    families: dict[str, dict] = {}
    for row in sorted(train, key=lambda item: int(str(item["id"]).split(":")[1])):
        families.setdefault(row["group_id"], row)
    eligible = []
    for group, row in families.items():
        if group in held_groups or row["id"] in held_ids:
            continue
        article = cleaned[row["source_line"]]
        words = len(article["content"].split())
        ordinal = datetime.fromisoformat(article["date"].replace("Z", "+00:00")).timestamp()
        eligible.append({
            "id": row["id"], "group_id": group, "title": row["title"], "source_line": row["source_line"],
            "words": words, "ordinal": ordinal, "date": article["date"],
            "dear": row["title"].lower().startswith("dear saastr"),
            "in_checkpoint250": row["id"] in sft_ids,
        })
    if len(eligible) != 1577:
        raise SystemExit(f"expected 1577 eligible families, found {len(eligible)}")
    by_id = {row["id"]: row for row in eligible}
    forced_ids = list(ORDER)
    forced_groups = set()
    forced = []
    ledger_by_id = {row["id"]: row for row in train}
    for item_id in forced_ids:
        ledger = ledger_by_id[item_id]
        article = cleaned[ledger["source_line"]]
        forced.append({
            "id": item_id, "group_id": ledger["group_id"], "title": ledger["title"],
            "source_line": ledger["source_line"], "words": len(article["content"].split()),
            "ordinal": datetime.fromisoformat(article["date"].replace("Z", "+00:00")).timestamp(),
            "date": article["date"], "dear": ledger["title"].lower().startswith("dear saastr"),
            "in_checkpoint250": item_id in sft_ids, "selection": "forced_original_12",
        })
        forced_groups.add(ledger["group_id"])
    length_low, length_high = tertile_edges([row["words"] for row in eligible])
    date_low, date_high = tertile_edges([row["ordinal"] for row in eligible])

    def label(row: dict) -> dict:
        row = dict(row)
        row["format"] = "dear_saastr" if row["dear"] else "conventional"
        row["length_bin"] = bucket(row["words"], length_low, length_high)
        row["period_bin"] = bucket(row["ordinal"], date_low, date_high)
        row["cell"] = f"{row['format']}|{row['length_bin']}|{row['period_bin']}"
        row["rank_key"] = hashlib.sha256(f"{SEED}:{row['group_id']}".encode()).hexdigest()
        return row

    eligible = [label(row) for row in eligible]
    forced = [label(row) for row in forced]
    remainder = [row for row in eligible if row["group_id"] not in forced_groups]
    if len(remainder) != 1565:
        raise SystemExit(f"expected 1565 remainder families, found {len(remainder)}")
    counts: dict[str, int] = {}
    for row in remainder:
        counts[row["cell"]] = counts.get(row["cell"], 0) + 1
    quota_500 = allocate(counts, 500)
    quota_116 = allocate(counts, 116, quota_500)
    if any(quota_116[key] > quota_500[key] for key in counts):
        raise SystemExit("116-pair quotas are not nested in the 500-pair quotas")
    cells: dict[str, list[dict]] = {}
    for row in remainder:
        cells.setdefault(row["cell"], []).append(row)
    for rows in cells.values():
        rows.sort(key=lambda item: item["rank_key"])
    drawn = []
    ranking = []
    for cell, rows in sorted(cells.items()):
        for index, row in enumerate(rows):
            ranking.append({
                "id": row["id"], "group_id": row["group_id"], "cell": cell,
                "rank_in_cell": index, "in_128": index < quota_116[cell], "in_512": index < quota_500[cell],
            })
            if index < quota_116[cell]:
                picked = dict(row)
                picked["selection"] = "stratified_remainder"
                drawn.append(picked)
    if len(drawn) != 116:
        raise SystemExit(f"expected 116 drawn families, found {len(drawn)}")
    selected = forced + drawn
    rng1, rng2 = random.Random(SEED), random.Random(SEED + 1)
    pass1 = [row["id"] for row in selected]
    pass2 = list(pass1)
    rng1.shuffle(pass1)
    rng2.shuffle(pass2)
    if pass1[:12] == ORDER or pass2[:12] == ORDER:
        raise SystemExit("a pass kept the original pair order in front")
    reusable = {}
    for row in read_jsonl(PAIRS):
        reusable[row["id"]] = row["rejected"]
    if EXTRA.exists():
        for row in read_jsonl(EXTRA):
            reusable.setdefault(row["id"], row["rejected"])
    for index, row in enumerate(selected):
        row["position"] = index
        row["prompt"] = INSTRUCTION.format(title=row["title"])
        row["has_reusable_base_rejection"] = row["id"] in reusable
        article = cleaned[row["source_line"]]
        row["chosen"] = article["content"]
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    with (EXP / "raw" / "selected_families.jsonl").open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (EXP / "raw" / "nested_ranking.jsonl").open("w", encoding="utf-8") as handle:
        for row in ranking:
            handle.write(json.dumps(row) + "\n")
    (EXP / "metrics" / "pair_order.json").write_text(json.dumps({
        "seed_pass_1": SEED, "seed_pass_2": SEED + 1, "pass_1": pass1, "pass_2": pass2,
    }, indent=2) + "\n", encoding="utf-8")
    corpus = [label(row) if "cell" not in row else row for row in eligible]
    record = {
        "seed": SEED,
        "eligible_families": 1577,
        "forced_original_12": ORDER,
        "remainder_families": 1565,
        "drawn_remainder": 116,
        "length_tertile_word_edges": [length_low, length_high],
        "date_tertile_ordinal_edges": [date_low, date_high],
        "cell_counts_remainder": counts,
        "quota_116": quota_116,
        "quota_500": quota_500,
        "format_share_corpus": shares(corpus, "format"),
        "format_share_selected": shares(selected, "format"),
        "length_share_corpus": shares(corpus, "length_bin"),
        "length_share_selected": shares(selected, "length_bin"),
        "period_share_corpus": shares(corpus, "period_bin"),
        "period_share_selected": shares(selected, "period_bin"),
        "reusable_among_selected": sum(row["id"] in reusable for row in selected),
        "topic_stratum": "unavailable; the ledger topic repeats the title and tags are not a controlled vocabulary",
        "nested": "The 116 drawn families are the prefix of the 500-family quotas, which are a prefix of the ranked remainder.",
    }
    (EXP / "metrics" / "selection.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: record[key] for key in ("reusable_among_selected", "format_share_selected", "length_share_selected", "period_share_selected")}, indent=2))


if __name__ == "__main__":
    main()
