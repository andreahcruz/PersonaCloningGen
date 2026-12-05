"""Classify prompt_target_overlap blogs. Does not train or edit historical files."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
KNOWN_ROUNDUP = {"blog:2126", "blog:2998", "blog:2409", "blog:3055", "blog:3356"}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def words(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").casefold())


def spans(text: str, n: int = 12) -> set[tuple[str, ...]]:
    tokens = words(text)
    return {tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1)}


def first_line(body: str) -> str:
    for line in body.splitlines():
        if line.strip():
            return line.strip()
    return ""


def roundup(row: dict) -> bool:
    title = (row.get("title") or "").lower()
    return row.get("id") in KNOWN_ROUNDUP or ("session" in title and ("top 10" in title or "most popular" in title))


def classify_overlap(title: str, body: str, instruction: str) -> dict:
    title_spans = spans(title)
    body_spans = spans(body)
    instruction_spans = spans(instruction)
    shared = instruction_spans & body_spans
    # A real instruction leak is a 12-word span that is not contained in the title.
    # Function words such as "a" and "the" are not instruction boilerplate.
    shared_uses_template = any(span not in title_spans for span in shared)
    title_only = bool(shared) and not shared_uses_template
    line = first_line(body)
    line_words = words(line)
    title_words = words(title)
    heading = bool(title_words) and (line_words[: len(title_words)] == title_words or words(line) == title_words)
    rest = body
    if heading:
        parts = body.splitlines()
        for index, part in enumerate(parts):
            if part.strip():
                rest = "\n".join(parts[index + 1:]).lstrip()
                break
    rest_still_overlaps = bool(spans(instruction) & spans(rest)) if heading else True
    later = False
    if heading and title_spans:
        later = bool(title_spans & spans(rest))
    if shared_uses_template:
        cause = "instruction_boilerplate_in_body"
    elif not shared:
        cause = "no_12gram_now"
    elif heading and not rest_still_overlaps:
        cause = "leading_title_heading_only"
    elif heading and later:
        cause = "leading_heading_and_later_title_phrase"
    elif heading:
        cause = "leading_heading_plus_other_instruction_span"
    elif title_only:
        cause = "title_phrase_inside_body"
    else:
        cause = "other_instruction_span"
    return {
        "cause": cause,
        "shared_12grams": len(shared),
        "title_words": len(title_words),
        "heading_equals_title": heading,
        "overlap_survives_heading_removal": rest_still_overlaps if heading else None,
        "title_phrase_after_heading": later,
        "first_line": line[:240],
        "body_words": len(words(body)),
        "words_after_heading": len(words(rest)) if heading else None,
    }


def main() -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config"))
    sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-010-multitask-training/config"))
    from pilot_contract import canonical
    from repair import derive
    from transformers import AutoTokenizer

    cleaned = list(read_jsonl(CLEAN))
    by_line = {}
    for index, row in enumerate(cleaned, start=1):
        by_line[index] = row
        by_line[row.get("source_line", index)] = row
    blogs = [row for row in read_jsonl(LEDGER) if row.get("source") == "blog"]
    by_id = {row["id"]: row for row in blogs}
    family_contagion = defaultdict(set)
    for row in blogs:
        if not row.get("group_id"):
            continue
        for reason in row.get("reasons") or []:
            if reason != "excluded_family_sibling":
                family_contagion[row["group_id"]].add(reason)

    tokenizer = AutoTokenizer.from_pretrained(ROOT / "host_finetune/output/lemkin_lora_relabel", local_files_only=True)
    tokenizer.model_max_length = 10**9
    records = []
    for row in blogs:
        reasons = list(row.get("reasons") or [])
        if "prompt_target_overlap" not in reasons and reasons != ["excluded_family_sibling"]:
            continue
        source = by_line.get(row.get("source_line"))
        if source is None:
            raise RuntimeError(f"missing body for {row['id']}")
        body = source.get("content") or source.get("text") or ""
        if hashlib.sha256(body.encode()).hexdigest() != row["body_sha256"]:
            raise RuntimeError(f"body hash mismatch for {row['id']}")
        detail = classify_overlap(row.get("title") or "", body, row.get("instruction") or "")
        other = [reason for reason in reasons if reason != "prompt_target_overlap"]
        collateral = reasons == ["excluded_family_sibling"] and family_contagion[row.get("group_id")] <= {"prompt_target_overlap"}
        blocking = [reason for reason in other if reason != "excluded_family_sibling"]
        if roundup(row):
            blocking.append("session_roundup")
        if row.get("authorship") != "ordinary_source_record":
            blocking.append("authorship_" + str(row.get("authorship")))
        if row.get("split") not in {"train", "validation", "test"} or not row.get("group_id"):
            blocking.append("ownership")
        recoverable_cause = detail["cause"] in {
            "leading_title_heading_only",
            "leading_heading_and_later_title_phrase",
            "title_phrase_inside_body",
        }
        keep = (not blocking) and recoverable_cause and ("prompt_target_overlap" in reasons or collateral)
        contract = None
        tasks = []
        if keep:
            coded = canonical(tokenizer, {"instruction": row["instruction"], "input": "", "output": body.strip(), "document_id": row["id"]})
            if len(coded["input_ids"]) > 16384:
                keep = False
                blocking.append("canonical_capacity")
            else:
                contract = {"sequence_tokens": len(coded["input_ids"]), "supervised_tokens": coded["supervised"], "ends_with_eot": True}
                for task, _start, _end in derive(body):
                    tasks.append(task)
        records.append({
            "id": row["id"],
            "group_id": row.get("group_id"),
            "historical_split": row.get("split"),
            "authorship": row.get("authorship"),
            "ledger_reasons": reasons,
            "body_sha256": row["body_sha256"],
            "title": row.get("title"),
            "collateral_family_sibling": collateral,
            "recoverable": keep,
            "blocking_reasons": blocking,
            "available_tasks": (["complete_article"] + tasks) if keep else [],
            "recovery": "keep_authentic_body" if keep else "exclude",
            "heading_removed": False,
            **detail,
            **(contract or {}),
        })
    # Same-split near duplicates were outside the historical cross-split screen.
    # Hold the shorter body when word-trigram cosine is at least 0.80.
    recoverable_ids = {row["id"] for row in records if row["recoverable"]}
    bodies = {}
    for row in records:
        if row["id"] not in recoverable_ids:
            continue
        source = by_line[by_id[row["id"]]["source_line"]]
        bodies[row["id"]] = source.get("content") or ""

    def trigrams(text: str) -> set[str]:
        tokens = words(text)
        return {" ".join(tokens[index:index + 3]) for index in range(len(tokens) - 2)}

    import math
    held = {}
    ids = sorted(bodies)
    tri = {item: trigrams(bodies[item]) for item in ids}
    for left in range(len(ids)):
        for right in range(left + 1, len(ids)):
            a, b = tri[ids[left]], tri[ids[right]]
            score = len(a & b) / math.sqrt(len(a) * len(b)) if a and b else 0
            if score < 0.8:
                continue
            drop = ids[left] if len(words(bodies[ids[left]])) <= len(words(bodies[ids[right]])) else ids[right]
            keep_id = ids[right] if drop == ids[left] else ids[left]
            held[drop] = {"kept": keep_id, "cosine": round(score, 3)}
    for row in records:
        if row["id"] in held:
            row["recoverable"] = False
            row["recovery"] = "exclude"
            row["available_tasks"] = []
            row["blocking_reasons"] = row["blocking_reasons"] + ["near_duplicate_of_" + held[row["id"]]["kept"]]
            row["near_duplicate"] = held[row["id"]]
    recoverable = [row for row in records if row["recoverable"]]
    flagged = [row for row in records if "prompt_target_overlap" in row["ledger_reasons"]]
    summary = {
        "flagged_prompt_target_overlap": len(flagged),
        "flagged_cause": dict(Counter(row["cause"] for row in flagged)),
        "flagged_only_this_reason": sum(row["ledger_reasons"] == ["prompt_target_overlap"] for row in flagged),
        "flagged_with_other_ledger_reason": sum(len(row["ledger_reasons"]) > 1 for row in flagged),
        "other_reason_counts": dict(Counter(reason for row in flagged for reason in row["ledger_reasons"] if reason != "prompt_target_overlap")),
        "recoverable": len(recoverable),
        "recoverable_from_overlap_flag": sum(row["recoverable"] and "prompt_target_overlap" in row["ledger_reasons"] for row in records),
        "recoverable_collateral_siblings": sum(row["recoverable"] and row["collateral_family_sibling"] for row in records),
        "unrecoverable_flagged": sum(not row["recoverable"] for row in flagged),
        "recoverable_by_cause": dict(Counter(row["cause"] for row in recoverable)),
        "recoverable_by_split": dict(Counter(row["historical_split"] for row in recoverable)),
        "recoverable_families": len({row["group_id"] for row in recoverable}),
        "additional_complete": sum("complete_article" in row["available_tasks"] for row in recoverable),
        "additional_opening": sum("opening" in row["available_tasks"] for row in recoverable),
        "additional_continuation": sum("continuation" in row["available_tasks"] for row in recoverable),
        "recoverable_supervised_tokens": sum(row.get("supervised_tokens") or 0 for row in recoverable),
        "recoverable_words": {
            "min": min(row["body_words"] for row in recoverable),
            "median": sorted(row["body_words"] for row in recoverable)[len(recoverable) // 2],
            "max": max(row["body_words"] for row in recoverable),
        } if recoverable else {},
        "dear_saastr_recoverable": sum((row["title"] or "").lower().startswith("dear saastr") for row in recoverable),
        "heading_removal_would_clear_overlap": sum(row["cause"] == "leading_title_heading_only" for row in flagged),
        "heading_removal_leaves_under_50_words": sum(
            row["cause"] == "leading_title_heading_only" and (row["words_after_heading"] or 0) < 50 for row in flagged
        ),
    }
    EXP.joinpath("metrics").mkdir(exist_ok=True)
    EXP.joinpath("raw").mkdir(exist_ok=True)
    (EXP / "metrics/overlap_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (EXP / "RECOVERABLE_BLOGS.jsonl").open("w", encoding="utf-8") as handle:
        for row in recoverable:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (EXP / "raw/overlap_classified.jsonl").open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
