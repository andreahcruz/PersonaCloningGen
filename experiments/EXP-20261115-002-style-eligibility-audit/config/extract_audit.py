"""Read-only audit extract. Does not train, label, or write outside this directory."""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config"))

from repair import attribution  # noqa: E402

EXEC = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
DESIGN_A = ROOT / "experiments/EXP-20261115-001-complete-document-sft/config/execution_dataset.jsonl"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
OWNERS = ROOT / "experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl"
CLEAN = {
    "blog": ROOT / "data/cleaned/jasonlemkin_blog.jsonl",
    "linkedin": ROOT / "data/cleaned/jasonlemkinlinkedin.jsonl",
    "x": ROOT / "data/cleaned/jasonlk_originals.jsonl",
}
RERUN = ROOT / "experiments/EXP-20261114-005-authentic-writing-phase1/SOCIAL_LABEL_PILOT_RERUN.jsonl"
FRESH = ROOT / "experiments/EXP-20261114-005-authentic-writing-phase1/SOCIAL_LABEL_VALIDATION.jsonl"
TOKENIZER = ROOT / "host_finetune/output/lemkin_lora_relabel"
PIN = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"
PROMO = re.compile(r"(?i)saastra?i|join us|register|tickets")
URL = re.compile(r"https?://\S+|t\.co/\S+")
ANNOUNCE = re.compile(
    r"(?i)\b(?:launch(?:ing|ed)?|announc\w*|hiring|webinar|summit|tickets|register|join us|"
    r"come to|we're hiring|job opening|now hiring)\b"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                yield line_no, json.loads(line)


def words(text: str) -> int:
    return len(text.split())


def load_tokenizer():
    from transformers import AutoTokenizer

    digest = sha256_file(TOKENIZER / "tokenizer.json")
    if digest != PIN:
        raise SystemExit(f"tokenizer pin mismatch {digest}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    tokenizer.model_max_length = 10**9
    return tokenizer


def batch_tokens(tokenizer, texts: list[str], batch: int = 64) -> list[int]:
    lengths = []
    for start in range(0, len(texts), batch):
        encoded = tokenizer(
            texts[start : start + batch],
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    return lengths


def load_lines(path: Path) -> dict[int, dict]:
    rows = {}
    for line_no, row in read_jsonl(path):
        rows[line_no] = row
    return rows


def exclusive_bucket(text: str) -> str:
    residue = URL.sub(" ", text)
    residue_n = words(residue)
    has_url = bool(URL.search(text))
    if has_url and residue_n <= 3:
        return "link_or_context"
    if PROMO.search(text) or ANNOUNCE.search(text):
        return "promo_announcement"
    if "?" in text:
        return "question_or_one_line"
    if words(text) <= 3:
        return "fragment"
    return "short_observation"


def spread(rows: list[dict], n: int = 8) -> list[dict]:
    if len(rows) <= n:
        return rows
    ordered = sorted(rows, key=lambda row: (row["words"], row["source_id"]))
    indexes = []
    for i in range(n):
        indexes.append(round(i * (len(ordered) - 1) / (n - 1)))
    picked = []
    seen = set()
    for index in indexes:
        row = ordered[index]
        if row["source_id"] in seen:
            continue
        seen.add(row["source_id"])
        picked.append(row)
    return picked


def main() -> None:
    raw = OUT / "raw"
    metrics = OUT / "metrics"
    raw.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer()

    train_rows = []
    for _, row in read_jsonl(EXEC):
        if row.get("split") == "train":
            train_rows.append(row)
    by_source = collections.defaultdict(list)
    for row in train_rows:
        by_source[row["source_document_id"]].append(row)
    auxiliary_ids = []
    for source_id, rows in by_source.items():
        tasks = {row["task"] for row in rows}
        if "complete_article" not in tasks and tasks & {"opening", "continuation"}:
            auxiliary_ids.append(source_id)
    auxiliary_ids.sort(key=lambda item: int(item.split(":")[1]))

    admitted = {}
    for _, row in read_jsonl(ADMITTED):
        if row["id"] in auxiliary_ids or row["source"] == "blog" and row["id"] in set(auxiliary_ids):
            admitted[row["id"]] = row
    blogs = load_lines(CLEAN["blog"])
    design_a_ids = set()
    design_a_tasks = collections.defaultdict(set)
    for _, row in read_jsonl(DESIGN_A):
        if row.get("split") == "train":
            design_a_ids.add(row["source_document_id"])
            design_a_tasks[row["source_document_id"]].add(row["task"])

    blog_records = []
    for source_id in auxiliary_ids:
        line_no = int(source_id.split(":")[1])
        source = blogs[line_no]
        body = source.get("content") or ""
        tasks = {}
        for row in by_source[source_id]:
            start, end = row["span"]
            passage = body[start:end]
            tasks[row["task"]] = {
                "execution_id": row["id"],
                "span": [start, end],
                "passage": passage,
                "words": words(passage),
                "output_equals_span": row["output"] == passage,
                "supervised_tokens_recorded": row["supervised_tokens"],
                "chat_tokens_recorded": row["tokens"],
                "instruction": row["instruction"],
            }
        record = {
            "source_id": source_id,
            "group_id": by_source[source_id][0]["group_id"],
            "source_file": "data/cleaned/jasonlemkin_blog.jsonl",
            "source_line": line_no,
            "title": source.get("title") or "",
            "date": source.get("date") or "",
            "url": source.get("url") or "",
            "body": body,
            "words": words(body),
            "chars": len(body),
            "tasks": tasks,
            "design_a_includes_complete": source_id in design_a_ids and design_a_tasks[source_id] == {"complete_article"},
            "design_a_tasks": sorted(design_a_tasks[source_id]),
            "admitted_authorship": admitted[source_id]["authorship"],
            "admitted_authorship_rule": admitted[source_id]["authorship_rule"],
            "admitted_split": admitted[source_id]["split"],
            "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "admitted_body_sha256": admitted[source_id]["body_sha256"],
        }
        ends = []
        for name in ("opening", "continuation"):
            if name in tasks:
                ends.append(tasks[name]["span"][1])
        covered_end = max(ends) if ends else 0
        tail = body[covered_end:]
        record["uncovered_tail"] = tail
        record["uncovered_tail_words"] = words(tail)
        record["hash_matches_admitted"] = record["body_sha256"] == record["admitted_body_sha256"]
        blog_records.append(record)

    bodies = [row["body"] for row in blog_records]
    passages = []
    passage_index = []
    for row in blog_records:
        for name, task in row["tasks"].items():
            passages.append(task["passage"])
            passage_index.append((row["source_id"], name))
    body_tokens = batch_tokens(tokenizer, bodies)
    passage_tokens = batch_tokens(tokenizer, passages)
    for row, count in zip(blog_records, body_tokens):
        row["body_tokens"] = count
    for (source_id, name), count in zip(passage_index, passage_tokens):
        match = next(row for row in blog_records if row["source_id"] == source_id)
        match["tasks"][name]["body_tokens"] = count

    public_blogs = []
    for row in blog_records:
        public = {key: value for key, value in row.items() if key != "body"}
        public_blogs.append(public)
    (raw / "auxiliary_only_blogs.json").write_text(
        json.dumps(public_blogs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    owners = {}
    for _, row in read_jsonl(OWNERS):
        if row.get("record_type") == "meta":
            continue
        owners.setdefault((row["source_file"], int(row["source_line"])), set()).add(
            (row["split"], row["group_id"])
        )

    short_counts = {}
    candidates = {}
    for medium, floor in (("x", 12), ("linkedin", 50)):
        field = "text" if medium == "x" else "content"
        filename = CLEAN[medium].name
        below = []
        authorship = collections.Counter()
        ownership = collections.Counter()
        buckets = collections.Counter()
        word_hist = collections.Counter()
        flags = collections.Counter()
        for line_no, source in read_jsonl(CLEAN[medium]):
            body = source.get(field) or ""
            count = words(body)
            if count >= floor:
                continue
            category, rule, _evidence = attribution(medium, source)
            own = owners.get((filename, line_no), set())
            if len(own) == 1:
                split, group_id = next(iter(own))
                ownership_resolution = "original"
            elif len(own) == 0:
                split, group_id = "unresolved", None
                ownership_resolution = "no_split_row"
            else:
                split, group_id = "unresolved", None
                ownership_resolution = "conflicting_split_rows"
            residue = words(URL.sub(" ", body))
            bucket = exclusive_bucket(body)
            record = {
                "source_id": f"{medium}:{line_no}",
                "source_file": f"data/cleaned/{filename}",
                "source_line": line_no,
                "group_id": group_id,
                "split": split,
                "ownership_resolution": ownership_resolution,
                "authorship": category,
                "authorship_rule": rule,
                "username": source.get("username"),
                "author": source.get("author"),
                "author_source": source.get("author_source"),
                "is_reply": bool(source.get("is_reply")),
                "is_repost_or_quote": bool(source.get("is_repost_or_quote")),
                "words": count,
                "residue_words": residue,
                "has_url": bool(URL.search(body)),
                "promo_event_regex": bool(PROMO.search(body)),
                "bucket": bucket,
                "text": body,
            }
            below.append(record)
            authorship[category] += 1
            ownership[f"{ownership_resolution}|{split}"] += 1
            buckets[bucket] += 1
            word_hist[count] += 1
            if record["has_url"]:
                flags["has_url"] += 1
            if record["promo_event_regex"]:
                flags["promo_event_regex"] += 1
            if "?" in body:
                flags["contains_question_mark"] += 1
            if record["is_reply"]:
                flags["is_reply"] += 1
            if record["is_repost_or_quote"]:
                flags["is_repost_or_quote"] += 1
            if re.search(r"(?:\.\.\.|\u2026)\s*$", body):
                flags["ellipsis_ending"] += 1
        token_lengths = batch_tokens(tokenizer, [row["text"] for row in below], batch=128)
        for row, count in zip(below, token_lengths):
            row["body_tokens"] = count
        picked = []
        grouped = collections.defaultdict(list)
        for row in below:
            grouped[row["bucket"]].append(row)
        for bucket, rows in grouped.items():
            for row in spread(rows, 10):
                picked.append(row)
        short_counts[medium] = {
            "below_word_floor": len(below),
            "word_floor": floor,
            "authorship": dict(authorship),
            "ownership": dict(ownership),
            "exclusive_bucket": dict(buckets),
            "word_histogram": {str(key): word_hist[key] for key in sorted(word_hist)},
            "flags": dict(flags),
            "body_token_min": min(token_lengths) if token_lengths else None,
            "body_token_max": max(token_lengths) if token_lengths else None,
        }
        candidates[medium] = picked
        (raw / f"short_{medium}_candidates.json").write_text(
            json.dumps(picked, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    label_rows = []
    for name, path in (("rerun", RERUN), ("fresh", FRESH)):
        x_lines = None
        li_lines = None
        for _, row in read_jsonl(path):
            medium = row["format"]
            if medium == "x":
                x_lines = x_lines or load_lines(CLEAN["x"])
                body = x_lines[row["source_line"]].get("text") or ""
            else:
                li_lines = li_lines or load_lines(CLEAN["linkedin"])
                body = li_lines[row["source_line"]].get("content") or ""
            label_rows.append(
                {
                    "file": name,
                    "pilot_id": row["pilot_id"],
                    "source_id": row["source_document_id"],
                    "group_id": row["group_id"],
                    "split": row["split"],
                    "words": row["words"],
                    "authorship": row["authorship"],
                    "topic": row["topic"],
                    "angle": row["angle"],
                    "abstain": row["abstain"],
                    "reliable": row["reliable"],
                    "ambiguity": row["ambiguity"],
                    "risks": row["risks"],
                    "abstain_rule": row["abstain_rule"],
                    "angle_suppressed": row["angle_suppressed"],
                    "proposed_instruction": row["proposed_instruction"],
                    "body": body,
                    "body_words_recomputed": words(body),
                    "body_matches_label_words": words(body) == row["words"],
                }
            )
    label_tokens = batch_tokens(tokenizer, [row["body"] for row in label_rows], batch=64)
    for row, count in zip(label_rows, label_tokens):
        row["body_tokens"] = count
    (raw / "label_records.json").write_text(
        json.dumps(label_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (metrics / "counts.json").write_text(
        json.dumps(
            {
                "auxiliary_only_blogs": len(blog_records),
                "auxiliary_task_patterns": dict(
                    collections.Counter(
                        "+".join(sorted(row["tasks"])) for row in blog_records
                    )
                ),
                "design_a_complete_coverage": sum(row["design_a_includes_complete"] for row in blog_records),
                "hash_mismatches": sum(not row["hash_matches_admitted"] for row in blog_records),
                "span_mismatches": sum(
                    not task["output_equals_span"]
                    for row in blog_records
                    for task in row["tasks"].values()
                ),
                "short_posts": short_counts,
                "label_records": len(label_rows),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"blogs": len(blog_records), "labels": len(label_rows), "short": {k: v["below_word_floor"] for k, v in short_counts.items()}}))


if __name__ == "__main__":
    main()
