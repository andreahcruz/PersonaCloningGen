"""Select 24 train-owned blog families for a preference-pair feasibility pilot.

No training, no label changes, and no edits to source text. Gold-overlap,
validation, and test families are excluded. The prompt is the complete-post
contract from EXP-20261114-005.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
DISPOSITIONS = ROOT / "experiments/EXP-20261003-003-complete-source-sft-v3/raw/dispositions.jsonl"
BLOGS = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
EXECUTION = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
GOLD = ROOT / "data/openai_ft/lemkin_gold_eval.jsonl"
TOKENIZER = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"

TARGET = 24
MIN_BODY_TOKENS = 400
MAX_BODY_TOKENS = 1600
CLASSES = ("dear_saastr", "numbered_or_learnings", "first_person", "operator_essay")
TERTILES = ("short", "mid", "long")

from host_finetune.relabel_continuations import sentence_final  # noqa: E402
from host_finetune.split_groups import matches_gold_field  # noqa: E402
from host_finetune.train_only_index import gold_field_values  # noqa: E402


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def title_class(title: str) -> str:
    low = title.lower()
    if low.startswith("dear saastr"):
        return "dear_saastr"
    if re.match(r"^\d+\b", title) or "interesting learning" in low or re.search(r"\blearnings\b", low):
        return "numbered_or_learnings"
    if re.search(r"\b(I|I'd|I'm|I've|My|We|We're|Our)\b", title):
        return "first_person"
    return "operator_essay"


def contract_prompt(title: str) -> str:
    return f"Write a complete blog post in the style of Jason Lemkin about: {title.strip()}."


def main() -> None:
    from transformers import AutoTokenizer

    gold_urls = set()
    for row in read_jsonl(DISPOSITIONS):
        if "gold_overlap_family" in (row.get("reasons") or []) and row.get("source_url_or_id"):
            gold_urls.add(row["source_url_or_id"])
    blog_urls = {}
    with BLOGS.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                blog_urls[line_no] = json.loads(line).get("url") or ""
    gold_fields = gold_field_values(list(read_jsonl(GOLD)))
    consumed = {
        row["source_document_id"]
        for row in read_jsonl(EXECUTION)
        if row.get("task") == "complete_article"
    }
    docs = [row for row in read_jsonl(ADMITTED) if row.get("source") == "blog"]
    held_groups = {row["group_id"] for row in docs if row.get("split") in {"validation", "test"}}
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in docs:
        if row.get("split") == "train":
            by_group[row["group_id"]].append(row)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    census = {
        "train_blog_documents": sum(1 for row in docs if row.get("split") == "train"),
        "train_families": len(by_group),
        "excluded_gold_overlap_families": 0,
        "excluded_held_out_families": 0,
        "excluded_multi_document_families": 0,
        "excluded_not_admitted": 0,
        "excluded_not_sentence_final": 0,
        "excluded_token_band": 0,
        "eligible": 0,
    }
    eligible = []
    for group_id, rows in by_group.items():
        if group_id in held_groups:
            census["excluded_held_out_families"] += 1
            continue
        if len(rows) != 1:
            census["excluded_multi_document_families"] += 1
            continue
        row = rows[0]
        title = (row.get("title") or "").strip()
        if row.get("disposition") != "admitted" or row.get("authorship") != "ordinary_source_record" or not title:
            census["excluded_not_admitted"] += 1
            continue
        body = row.get("body") or ""
        url = blog_urls.get(int(row["source_line"]), "")
        gold_hit = url in gold_urls or any(
            matches_gold_field(body, title, value, field)[0]
            for _gold_id, field, value in gold_fields
        )
        if gold_hit:
            census["excluded_gold_overlap_families"] += 1
            continue
        if not sentence_final(body):
            census["excluded_not_sentence_final"] += 1
            continue
        body_tokens = len(tokenizer(body, add_special_tokens=False)["input_ids"])
        if body_tokens < MIN_BODY_TOKENS or body_tokens > MAX_BODY_TOKENS:
            census["excluded_token_band"] += 1
            continue
        census["eligible"] += 1
        eligible.append({
            "source_document_id": row["id"],
            "group_id": group_id,
            "split": "train",
            "source_line": row["source_line"],
            "source_url": url,
            "title": title,
            "title_class": title_class(title),
            "body": body,
            "body_sha256": row["body_sha256"],
            "body_tokens": body_tokens,
            "body_words": len(body.split()),
            "checkpoint_250_complete_article": row["id"] in consumed,
            "prompt": contract_prompt(title),
        })

    words = sorted(row["body_words"] for row in eligible)
    if len(words) < 3:
        raise SystemExit(f"eligible pool too small: {len(words)}")
    cuts = (words[len(words) // 3], words[(2 * len(words)) // 3])
    for row in eligible:
        if row["body_words"] <= cuts[0]:
            row["length_tertile"] = "short"
        elif row["body_words"] <= cuts[1]:
            row["length_tertile"] = "mid"
        else:
            row["length_tertile"] = "long"

    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in eligible:
        cells[(row["title_class"], row["length_tertile"])].append(row)
    for bucket in cells.values():
        bucket.sort(key=lambda row: row["group_id"])

    selected: list[dict] = []
    seen: set[str] = set()

    def take(row: dict) -> None:
        if row["group_id"] not in seen and len(selected) < TARGET:
            selected.append(row)
            seen.add(row["group_id"])

    for _pass in range(2):
        for kind in CLASSES:
            for tertile in TERTILES:
                bucket = cells[(kind, tertile)]
                want_seen = _pass == 1
                pick = next((row for row in bucket if row["group_id"] not in seen and row["checkpoint_250_complete_article"] == want_seen), None)
                if pick is None:
                    pick = next((row for row in bucket if row["group_id"] not in seen), None)
                if pick is not None:
                    take(pick)
    leftovers = sorted(
        (row for row in eligible if row["group_id"] not in seen),
        key=lambda row: row["group_id"],
    )
    for row in leftovers:
        take(row)
        if len(selected) >= TARGET:
            break
    if len(selected) != TARGET:
        raise SystemExit(f"selected {len(selected)}, wanted {TARGET}")

    for index, row in enumerate(selected, 1):
        row["pair_id"] = f"pref-{index:02d}"
        row.pop("body")

    cell_counts = {
        f"{kind}|{tertile}": len(cells[(kind, tertile)])
        for kind in CLASSES
        for tertile in TERTILES
    }
    report = {
        "selection_order": "lexicographic group_id inside each title-class and length cell; pass 1 prefers articles checkpoint 250 did not consume; not a random draw",
        "target": TARGET,
        "token_band": [MIN_BODY_TOKENS, MAX_BODY_TOKENS],
        "word_tertile_cuts": cuts,
        "census": census,
        "eligible_cell_counts_before_draw": cell_counts,
        "selected_class_counts": dict(__import__("collections").Counter(row["title_class"] for row in selected)),
        "selected_tertile_counts": dict(__import__("collections").Counter(row["length_tertile"] for row in selected)),
        "selected_seen_by_checkpoint_250": sum(row["checkpoint_250_complete_article"] for row in selected),
        "tokenizer": str(TOKENIZER.relative_to(ROOT)).replace("\\", "/"),
        "gold_overlap_urls": len(gold_urls),
        "held_out_blog_group_ids": len(held_groups),
    }
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "selection.json").write_text(json.dumps({"report": report, "items": selected}, indent=2), encoding="utf-8")
    (OUT / "metrics").mkdir(parents=True, exist_ok=True)
    (OUT / "metrics" / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
