"""Read-only coverage audit. Does not train or edit source files."""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config"))

from repair import attribution  # noqa: E402
from host_finetune.split_groups import assign_groups  # noqa: E402

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
OWNERSHIP = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/ownership_resolution.jsonl"
DESIGN = ROOT / "experiments/EXP-20261115-001-complete-document-sft/config/execution_dataset.jsonl"
CONTROL = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
CLEAN = {
    "blog": ROOT / "data/cleaned/jasonlemkin_blog.jsonl",
    "linkedin": ROOT / "data/cleaned/jasonlemkinlinkedin.jsonl",
    "x": ROOT / "data/cleaned/jasonlk_originals.jsonl",
}
DISPOSITIONS = ROOT / "experiments/EXP-20261003-003-complete-source-sft-v3/raw/dispositions.jsonl"
URL = re.compile(r"https?://\S+|t\.co/\S+")
PROMO = re.compile(
    r"(?i)\b(?:join us|register|tickets|we.?re hiring|now hiring|save the date|webinar|"
    r"job opening|apply now|speaker lineup|agenda)\b|saastra?i"
)
LINK_ONLY = re.compile(r"(?i)\b(?:my answer to|via @|check out)\b")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def train_ids(path: Path) -> set[str]:
    found = set()
    for row in read_jsonl(path):
        if row.get("split") == "validation":
            continue
        found.add(row["source_document_id"])
    return found


def words(text: str) -> int:
    return len((text or "").split())


def content_words(text: str) -> int:
    return len(URL.sub(" ", text or "").split())


def main() -> None:
    design = train_ids(DESIGN)
    control = train_ids(CONTROL)
    used = design | control
    ledger = {}
    reason_counts = collections.Counter()
    blog_rules = collections.Counter()
    admitted = collections.Counter()
    for row in read_jsonl(LEDGER):
        ledger[row["id"]] = row
        if row["source"] == "blog":
            blog_rules[row.get("authorship_rule")] += 1
        for reason in row.get("reasons") or []:
            reason_counts[(row["source"], reason)] += 1
        if row.get("disposition") == "admitted":
            admitted[(row["source"], row["split"])] += 1

    gold_keys = set()
    if DISPOSITIONS.is_file():
        for row in read_jsonl(DISPOSITIONS):
            if "gold_overlap_family" in (row.get("reasons") or []):
                gold_keys.add((row.get("source_file"), int(row.get("source_line") or 0)))

    cleaned_counts = collections.Counter()
    short_rows = []
    unused_blogs = []
    reposts = collections.Counter()
    for medium, path in CLEAN.items():
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                source = json.loads(line)
                body = source.get("text" if medium == "x" else "content") or ""
                count = words(body)
                cleaned_counts[(medium, "rows")] += 1
                floor = 12 if medium == "x" else 50
                doc_id = f"{medium}:{line_no}"
                record = ledger.get(doc_id)
                if count >= floor:
                    cleaned_counts[(medium, "at_or_above_floor")] += 1
                else:
                    cleaned_counts[(medium, "below_floor")] += 1
                if medium == "x" and (source.get("is_repost_or_quote") or str(body).startswith("RT @")):
                    reposts["x_repost_marker"] += 1
                if medium == "blog" and doc_id not in used and count >= 50:
                    unused_blogs.append({
                        "id": doc_id,
                        "title": source.get("title") or "",
                        "words": count,
                        "split": None if record is None else record.get("split"),
                        "group_id": None if record is None else record.get("group_id"),
                        "disposition": None if record is None else record.get("disposition"),
                        "authorship": None if record is None else record.get("authorship"),
                        "authorship_rule": None if record is None else record.get("authorship_rule"),
                        "reasons": [] if record is None else record.get("reasons") or [],
                        "supervised_tokens": None if record is None else record.get("supervised_tokens"),
                        "in_design_a": doc_id in design,
                        "in_checkpoint_250": doc_id in control,
                    })
                if medium != "blog" and count < floor:
                    category, rule, _evidence = attribution(medium, source)
                    leftover = content_words(body)
                    has_url = bool(URL.search(body))
                    promo = bool(PROMO.search(body))
                    ellipsis = bool(re.search(r"(?:\.\.\.|\u2026)\s*$", body))
                    question = "?" in body
                    link_only = has_url and leftover < 12
                    missing = (has_url and leftover < 8) or bool(LINK_ONLY.search(body))
                    fragment = ellipsis or count <= 3
                    authorship_ok = category in {"confirmed_target_author", "target_author_mentions_other"}
                    style_reject = None
                    if not authorship_ok:
                        style_reject = "authorship"
                    elif link_only:
                        style_reject = "link_dependence"
                    elif promo:
                        style_reject = "promotion_or_announcement"
                    elif fragment:
                        style_reject = "incomplete_or_fragment"
                    elif missing:
                        style_reject = "missing_context"
                    style_accept = style_reject is None
                    topic_ready = style_accept and count >= 8 and not has_url
                    owned = record.get("split") if record else "below_floor_not_in_length_ledger"
                    short_rows.append({
                        "id": doc_id,
                        "source": medium,
                        "source_file": path.name,
                        "source_line": line_no,
                        "words": count,
                        "split": owned,
                        "group_id": None if record is None else record.get("group_id"),
                        "authorship": category,
                        "authorship_rule": rule,
                        "has_url": has_url,
                        "promo": promo,
                        "ellipsis": ellipsis,
                        "question": question,
                        "style_accept": style_accept,
                        "style_reject": style_reject,
                        "topic_ready_without_model": topic_ready,
                        "body": body,
                        "gold_family_source": (path.name, line_no) in gold_keys,
                    })

    ownership = {row["id"]: row for row in read_jsonl(OWNERSHIP)}
    inherited = 0
    unresolved_style = []
    for row in short_rows:
        owner = ownership.get(row["id"])
        if owner and owner.get("split") not in {None, "unresolved"}:
            row["split"] = owner["split"]
            row["group_id"] = owner.get("group_id")
            row["ownership"] = owner.get("ownership_resolution")
            inherited += 1
        else:
            row["ownership"] = "unresolved"
            if row["style_accept"] and not row["gold_family_source"]:
                unresolved_style.append(row)

    proposal_rows = []
    for row in unresolved_style:
        proposal_rows.append({
            "instruction": row["id"],
            "output": row["body"],
            "source": row["source"],
            "source_file": row["source_file"],
            "source_line": str(row["source_line"]),
        })
    assignments = []
    if proposal_rows:
        assignments, _pairs = assign_groups(proposal_rows)
    proposed = collections.Counter()
    for row, assignment in zip(unresolved_style, assignments):
        row["proposed_split"] = assignment["split"]
        row["proposed_group_id"] = assignment["group_id"]
        proposed[(row["source"], assignment["split"])] += 1
        if assignment["split"] != "train":
            row["train_proposal"] = False
        else:
            row["train_proposal"] = True

    def pack(rows):
        return {
            "n": len(rows),
            "by_source_split": {f"{source}:{split}": count for (source, split), count in collections.Counter((row["source"], row.get("split")) for row in rows).items()},
            "style_accept": sum(row["style_accept"] for row in rows),
            "style_reject": dict(collections.Counter(row["style_reject"] for row in rows if row["style_reject"])),
            "topic_ready_without_model": sum(row["topic_ready_without_model"] for row in rows),
            "questions": sum(row["question"] for row in rows),
            "authorship": dict(collections.Counter(row["authorship"] for row in rows)),
        }

    unused_summary = {
        "n": len(unused_blogs),
        "by_disposition": dict(collections.Counter(row["disposition"] for row in unused_blogs)),
        "by_split": dict(collections.Counter(row["split"] for row in unused_blogs)),
        "by_rule": dict(collections.Counter(row["authorship_rule"] for row in unused_blogs)),
        "admitted_train": [
            {key: row[key] for key in ("id", "title", "words", "group_id", "supervised_tokens", "authorship")}
            for row in unused_blogs
            if row["disposition"] == "admitted" and row["split"] == "train"
        ],
    }
    admitted_unused_tokens = collections.Counter()
    admitted_unused_docs = collections.Counter()
    for row in ledger.values():
        if row.get("disposition") != "admitted" or row.get("split") != "train":
            continue
        if row["id"] in design:
            continue
        admitted_unused_docs[row["source"]] += 1
        admitted_unused_tokens[row["source"]] += int(row.get("supervised_tokens") or 0)

    report = {
        "cleaned": {f"{medium}:{kind}": count for (medium, kind), count in cleaned_counts.items()},
        "admitted_from_ledger": {f"{source}:{split}": count for (source, split), count in admitted.items()},
        "design_a_train_documents": len(design),
        "checkpoint_250_train_documents": len(control),
        "unused_blogs": unused_summary,
        "admitted_train_not_in_design_a": {"documents": dict(admitted_unused_docs), "supervised_tokens": dict(admitted_unused_tokens)},
        "exclusion_reasons": {f"{source}:{reason}": count for (source, reason), count in reason_counts.items()},
        "blog_authorship_rules_length_eligible": dict(blog_rules),
        "reposts": dict(reposts),
        "short_posts": pack(short_rows),
        "short_posts_with_existing_split": inherited,
        "short_style_new_families_proposed_split": {f"{source}:{split}": count for (source, split), count in proposed.items()},
        "note": "proposed_split applies the canonical 80/10/10 group assignment only to unresolved style-accepted short posts. It is not an official split file. Unresolved posts are not training rows.",
    }
    (OUT / "metrics").mkdir(exist_ok=True)
    (OUT / "raw").mkdir(exist_ok=True)
    (OUT / "metrics/coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest_rows = []
    for row in unused_blogs:
        manifest_rows.append({key: row[key] for key in row if key != "body"})
    with (OUT / "raw/unused_blogs.jsonl").open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (OUT / "raw/short_social_flags.jsonl").open("w", encoding="utf-8") as handle:
        for row in short_rows:
            slim = {key: value for key, value in row.items() if key != "body"}
            handle.write(json.dumps(slim, ensure_ascii=False) + "\n")
    print(json.dumps({
        "unused_blogs": unused_summary["n"],
        "admitted_train_unused_blogs": len(unused_summary["admitted_train"]),
        "admitted_train_not_in_design_a": report["admitted_train_not_in_design_a"],
        "short_style_accept": report["short_posts"]["style_accept"],
        "proposed": report["short_style_new_families_proposed_split"],
    }, indent=2))


if __name__ == "__main__":
    main()
