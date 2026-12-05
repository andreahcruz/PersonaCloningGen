"""Select family-disjoint authentic passages. Does not rewrite them."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from host_finetune.relabel_continuations import sentence_final
from host_finetune.train_only_index import (
    DEFAULT_ASSIGNMENTS,
    DEFAULT_DATASET,
    DEFAULT_GOLD_DISPOSITIONS,
    DEFAULT_GOLD_EVAL,
    assignment_rows,
    blocked_group_ids,
    headline_overlap_groups,
    load_jsonl,
)

DEV_QUESTIONS = ROOT / "experiments/EXP-20261108-003-gold-exposure-review/raw/development_questions.jsonl"
GATES = json.loads((EXP / "config/gates.json").read_text(encoding="utf-8"))
SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
PROMO_RE = re.compile(r"\b(we're hiring|we are hiring|use code|tickets?\b|register now|our sponsors)\b", re.I)
NUMBER_RE = re.compile(r"\$[\d,]+|\b\d+(?:\.\d+)?%|\b\d{2,}\b")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def words(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    cursor = 0
    for match in SENT_SPLIT.finditer(text):
        end = match.start()
        if text[cursor:end].strip():
            spans.append((cursor, end))
        cursor = match.end()
    if text[cursor:].strip():
        spans.append((cursor, len(text)))
    return spans


def passage_from(text: str, group_id: str) -> dict | None:
    spans = sentence_spans(text)
    if len(spans) < 2:
        return None
    low, high = GATES["blog_passage_words"]
    start = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) % len(spans)
    for offset in range(len(spans)):
        begin = (start + offset) % len(spans)
        count = 0
        end = begin
        for index in range(begin, len(spans)):
            count += len(words(text[spans[index][0]:spans[index][1]]))
            end = index
            if count >= low:
                break
        snippet = text[spans[begin][0]:spans[end][1]].strip()
        if low <= len(words(snippet)) <= high and sentence_final(snippet):
            return {
                "unit": "passage",
                "char_start": spans[begin][0],
                "char_end": spans[end][1],
                "text": snippet,
            }
    return None


def eligible_row(row: dict, rec: dict) -> dict | None:
    medium = rec.get("source_platform")
    if medium not in GATES["targets"]:
        return None
    text = (row.get("output") or "").strip()
    if not text or not sentence_final(text) or PROMO_RE.search(text):
        return None
    if len(URL_RE.findall(text)) >= 3:
        return None
    count = len(words(text))
    if medium == "blog":
        if count < GATES["blog_passage_words"][1]:
            return None
        snippet = passage_from(text, rec["group_id"])
        if snippet is None:
            return None
    else:
        band = GATES["linkedin_words"] if medium == "linkedin" else GATES["x_words"]
        if not (band[0] <= count <= band[1]):
            return None
        snippet = {"unit": "full_post", "char_start": 0, "char_end": len(text), "text": text}
    body = snippet["text"]
    return {
        "group_id": rec["group_id"],
        "medium": medium,
        "row_index": int(rec["row_index"]),
        "source_file": rec.get("source_file"),
        "source_line": rec.get("source_line"),
        "split": rec.get("split"),
        "source_words": count,
        "source_sha256": sha(text),
        "passage_sha256": sha(body),
        "passage_words": len(words(body)),
        "number_count": len(NUMBER_RE.findall(body)),
        **snippet,
    }


def main() -> None:
    dataset = load_jsonl(DEFAULT_DATASET)
    assignments = assignment_rows(load_jsonl(DEFAULT_ASSIGNMENTS))
    blocked = blocked_group_ids(assignments, load_jsonl(DEFAULT_GOLD_DISPOSITIONS))
    headline, _details = headline_overlap_groups(dataset, assignments, load_jsonl(DEFAULT_GOLD_EVAL), blocked)
    by_group: dict[str, set[str]] = defaultdict(set)
    for rec in assignments:
        by_group[rec["group_id"]].add(rec.get("split"))
    cross = {group for group, splits in by_group.items() if splits != {"train"}}
    dev_groups = {json.loads(line)["group_id"] for line in DEV_QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()}
    raw_pools: dict[str, dict[str, dict]] = {medium: {} for medium in GATES["targets"]}
    for row, rec in zip(dataset, assignments):
        group = rec["group_id"]
        if rec.get("split") != "train" or group in blocked or group in headline or group in cross or group in dev_groups:
            continue
        item = eligible_row(row, rec)
        if item is None:
            continue
        raw_pools[item["medium"]].setdefault(group, item)
    owners: dict[str, list[dict]] = defaultdict(list)
    for groups in raw_pools.values():
        for group, item in groups.items():
            owners[group].append(item)
    pools = {medium: {} for medium in GATES["targets"]}
    for group, items in owners.items():
        items.sort(key=lambda item: item["medium"])
        pick = items[hashlib.sha256(group.encode("utf-8")).digest()[1] % len(items)]
        pools[pick["medium"]][group] = pick
    chosen = []
    used_groups: set[str] = set()
    for medium, target in GATES["targets"].items():
        rows = [item for item in pools[medium].values() if item["group_id"] not in used_groups]
        rows.sort(key=lambda item: item["passage_words"])
        if not rows:
            continue
        terciles = [rows[: len(rows) // 3], rows[len(rows) // 3: 2 * len(rows) // 3], rows[2 * len(rows) // 3:]]
        for bucket in terciles:
            bucket.sort(key=lambda item: item["group_id"])
        picked = []
        while len(picked) < target and any(terciles):
            for bucket in terciles:
                while bucket and len(picked) < target:
                    item = bucket.pop(0)
                    if item["group_id"] in used_groups:
                        continue
                    used_groups.add(item["group_id"])
                    picked.append(item)
                    break
        ordered = sorted(picked, key=lambda item: item["passage_words"])
        short_cut = ordered[len(ordered) // 3]["passage_words"]
        long_cut = ordered[min(len(ordered) - 1, 2 * len(ordered) // 3)]["passage_words"]
        for index, item in enumerate(picked):
            digest = hashlib.sha256(item["group_id"].encode("utf-8")).digest()[0]
            item = dict(item)
            item["pair_id"] = f"{medium}-{index + 1:03d}"
            item["partition"] = "dev" if digest % 5 == 0 else "train"
            item["length_tercile"] = "short" if item["passage_words"] <= short_cut else "long" if item["passage_words"] > long_cut else "mid"
            chosen.append(item)
    out = EXP / "raw/passages.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen), encoding="utf-8")
    summary = {
        "n": len(chosen),
        "by_medium": {medium: sum(row["medium"] == medium for row in chosen) for medium in GATES["targets"]},
        "by_partition": {name: sum(row["partition"] == name for row in chosen) for name in ("train", "dev")},
        "families": len({row["group_id"] for row in chosen}),
        "excluded_gold_families": len(blocked),
        "excluded_headline_overlap_families": len(headline),
        "excluded_non_train_families": len(cross),
        "excluded_development_question_families": len(dev_groups),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/selection.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
