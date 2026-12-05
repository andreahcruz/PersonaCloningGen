"""Read the 4,000 executed checkpoint-250 visits. Does not train."""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EXEC = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
PLAN = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/proposed_exposure_plan.jsonl"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
INCLUDED = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl"
PERSPECTIVE = ROOT / "experiments/EXP-20261121-001-perspective-sft/SOURCE_BACKED_PERSPECTIVE_EXAMPLES.jsonl"
VISITS = 4000
SENTENCE_END = re.compile(r"[.!?\"'”)]\s*$")
TAIL_BOILER = re.compile(r"(?i)(https?://|\brelated\b|\bapply\b|\(note:)")
GUEST_BODY = re.compile(
    r"(?i)\b(?:guest post|guest author|guest article|sponsored post|transcript|fireside chat)\b"
)
SPEAKER = re.compile(r"(?m)^([A-Z][a-z]+ [A-Z][a-z]+):\s")
INTERVIEW_LEAD = re.compile(r"(?i)\b(?:interview|recap|fireside|panel)\b")
ADMITTED_AUTHOR = {
    "ordinary_source_record",
    "confirmed_target_author",
    "target_author_mentions_other",
}


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def title_of(row: dict) -> str:
    instruction = row.get("instruction") or ""
    marker = " about: "
    if marker in instruction:
        return instruction.split(marker, 1)[1].strip()
    return (row.get("title") or instruction).strip()


def is_question_dear(title: str) -> bool:
    text = title.lower().lstrip()
    return text.startswith("dear saastr") and "?" in title


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bucket(row: dict) -> str:
    if row["task"] == "complete_article":
        return "complete_blog_article"
    if row["task"] == "opening":
        return "blog_opening"
    if row["task"] == "continuation":
        return "blog_continuation"
    if row["source"] == "linkedin":
        return "linkedin"
    if row["source"] == "x":
        return "x"
    return row["task"]


def main() -> None:
    visits = read_jsonl(EXEC, VISITS)
    plan = read_jsonl(PLAN, VISITS)
    if len(visits) != VISITS or len(plan) != VISITS:
        raise SystemExit("expected 4,000 executed visits")
    if [row["id"] for row in visits] != [row["row_id"] for row in plan]:
        raise SystemExit("execution order does not match the exposure plan")
    ledger = {row["id"]: row for row in read_jsonl(LEDGER)}
    tokens = collections.Counter()
    counts = collections.Counter()
    for row in visits:
        name = bucket(row)
        counts[name] += 1
        tokens[name] += int(row["supervised_tokens"])
    dear_visits = [row for row in visits if title_of(row).lower().lstrip().startswith("dear saastr")]
    conventional_blog = [
        row for row in visits if row["source"] == "blog" and row not in dear_visits
    ]
    # identity by id, not object identity
    dear_ids = {row["id"] for row in dear_visits}
    conventional_blog = [row for row in visits if row["source"] == "blog" and row["id"] not in dear_ids]
    instructions = collections.Counter(row["instruction"] for row in visits)
    families = collections.Counter(row["source_document_id"] for row in visits)
    repeated_families = {key: value for key, value in families.items() if value > 1}
    family_patterns = collections.Counter()
    by_doc = collections.defaultdict(list)
    for row in visits:
        by_doc[row["source_document_id"]].append(row["task"] if row["task"] != "complete_short" else row["source"])
    for tasks in by_doc.values():
        family_patterns[tuple(sorted(tasks))] += 1
    truncated_complete = []
    hard_cuts = []
    boiler_tails = []
    for row in visits:
        if row["task"] != "complete_article":
            continue
        text = (row["output"] or "").rstrip()
        if SENTENCE_END.search(text):
            continue
        truncated_complete.append(row["id"])
        tail = text[-160:]
        if TAIL_BOILER.search(tail):
            boiler_tails.append(row["id"])
        else:
            hard_cuts.append(row["id"])
    partial_tasks = counts["blog_opening"] + counts["blog_continuation"]
    authorship = collections.Counter()
    guest_body = []
    for row in visits:
        record = ledger.get(row["source_document_id"], {})
        authorship[record.get("authorship") or "missing_ledger"] += 1
        lead = (row["output"] or "")[:800]
        speakers = SPEAKER.findall(lead)
        if GUEST_BODY.search(lead) or (INTERVIEW_LEAD.search(lead) and len(set(speakers)) >= 1) or len(set(speakers)) >= 2:
            guest_body.append(row["source_document_id"])
    included = read_jsonl(INCLUDED)
    question_dear = [row for row in included if is_question_dear(row.get("title") or "")]
    visited_docs = set(families)
    encountered = [row["id"] for row in question_dear if row["id"] in visited_docs]
    guest_rows = []
    survivors = []
    for row in question_dear:
        record = ledger[row["id"]]
        historical = record.get("authorship") in ADMITTED_AUTHOR
        # Body is not on the included file. Use the visit output when the
        # document was executed, otherwise the ledger has no body. The stricter
        # scan uses the complete-article target when one was executed.
        guest_rows.append({
            "id": row["id"],
            "authorship": record.get("authorship"),
            "authorship_rule": record.get("authorship_rule"),
            "historical_filter_pass": historical,
            "encountered": row["id"] in visited_docs,
        })
        if historical:
            survivors.append(row["id"])
    perspective_ids = set()
    if PERSPECTIVE.is_file():
        perspective_ids = {row["source_id"] for row in read_jsonl(PERSPECTIVE)}
    blog_visit_docs = {row["source_document_id"] for row in visits if row["source"] == "blog"}
    included_ids = {row["id"] for row in included}
    social_ledger = [row for row in ledger.values() if row["source"] in {"linkedin", "x"} and row["split"] == "train" and row["disposition"] == "admitted"]
    social_visited = {row["source_document_id"] for row in visits if row["source"] in {"linkedin", "x"}}
    report = {
        "executed_visits": len(visits),
        "plan_order_matches_execution": True,
        "execution_sha256": sha(EXEC),
        "plan_prefix_sha256": hashlib.sha256("\n".join(json.dumps(row, ensure_ascii=False) for row in plan).encode()).hexdigest(),
        "supervised_tokens": sum(tokens.values()),
        "visits_by_bucket": dict(counts),
        "supervised_tokens_by_bucket": dict(tokens),
        "dear_saastr_visits": len(dear_visits),
        "dear_saastr_documents": len({row["source_document_id"] for row in dear_visits}),
        "dear_saastr_supervised_tokens": sum(row["supervised_tokens"] for row in dear_visits),
        "conventional_blog_visits": len(conventional_blog),
        "conventional_blog_documents": len({row["source_document_id"] for row in conventional_blog}),
        "conventional_blog_supervised_tokens": sum(row["supervised_tokens"] for row in conventional_blog),
        "unique_instructions": len(instructions),
        "instructions_used_more_than_once": sum(1 for value in instructions.values() if value > 1),
        "most_common_instructions": instructions.most_common(6),
        "unique_source_documents": len(families),
        "documents_with_repeated_visits": len(repeated_families),
        "max_visits_per_document": max(families.values()),
        "family_task_patterns": {"+".join(key): value for key, value in family_patterns.most_common(12)},
        "complete_articles_without_sentence_ending": len(truncated_complete),
        "complete_articles_ending_on_link_or_related": len(boiler_tails),
        "complete_articles_hard_cut": len(hard_cuts),
        "opening_or_continuation_visits": partial_tasks,
        "ledger_authorship_of_visits": dict(authorship),
        "visits_with_guest_or_interview_markers": len(set(guest_body)),
        "question_titled_dear_saastr_in_included_train": len(question_dear),
        "question_titled_definition": "EXP-20261118-001 included train rows whose title starts with Dear SaaStr and contains a question mark",
        "question_titled_encountered_by_checkpoint_250": len(encountered),
        "question_titled_not_encountered": len(question_dear) - len(encountered),
        "question_titled_historical_authorship_pass": len(survivors),
        "question_titled_historical_authorship_fail": len(question_dear) - len(survivors),
        "included_train_blogs": len(included_ids),
        "included_train_blogs_already_visited": len(included_ids & blog_visit_docs),
        "included_train_blogs_not_visited": len(included_ids - blog_visit_docs),
        "admitted_train_social_documents": len(social_ledger),
        "admitted_train_social_visited": len(social_visited),
        "admitted_train_social_not_visited": len({row["id"] for row in social_ledger} - social_visited),
        "perspective_example_sources": len(perspective_ids),
        "perspective_sources_already_visited": len(perspective_ids & blog_visit_docs),
        "social_prompt_is_generic": instructions["Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway"] == 300
        and instructions["Write an X post in the style of Jason Lemkin about: a sharp SaaS observation"] == 700,
        "training_started": False,
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "training_mixture.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw" / "dear_saastr_question_titles.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in guest_rows),
        encoding="utf-8",
    )
    print(json.dumps({key: report[key] for key in (
        "executed_visits", "supervised_tokens", "visits_by_bucket", "supervised_tokens_by_bucket",
        "question_titled_dear_saastr_in_included_train", "question_titled_encountered_by_checkpoint_250",
        "question_titled_historical_authorship_pass", "included_train_blogs_not_visited",
        "admitted_train_social_not_visited", "visits_with_guest_or_interview_markers",
        "complete_articles_without_sentence_ending", "complete_articles_ending_on_link_or_related", "complete_articles_hard_cut", "social_prompt_is_generic",
    )}, indent=2))


if __name__ == "__main__":
    main()
