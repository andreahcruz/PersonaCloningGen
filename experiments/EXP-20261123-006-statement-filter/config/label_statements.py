"""Label every saved EDITORS candidate. Neutral is not assigned here.

A statement with a bad number is incorrect. A near-copy of the author's sentence is
stylistically contaminated. Anything else that is still well formed is left for reading.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
OLD = ROOT / "experiments/EXP-20261123-002-editors-style-imitation"
QWEN = ROOT / "experiments/EXP-20261123-005-qwen-neutral-audit"
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
NUMBER_RE = re.compile(r"(?<![\d.])\d[\d,]*(?:\.\d+)?(?!\d)")
RHETORIC_RE = re.compile(r"\b(?:I|me|my|we|our|you|your|folks|gonna|wanna)\b|!", re.IGNORECASE)
TOKEN_RE = re.compile(r"[A-Za-z0-9$%+]+")


def numbers(text: str) -> list[str]:
    return [item.replace(",", "") for item in NUMBER_RE.findall(text or "")]


def tokens(text: str) -> set[str]:
    return {item.lower() for item in TOKEN_RE.findall(text or "")}


def norm(text: str) -> str:
    return (text or "").replace("\u2019", "'").replace("\u2018", "'")


def load_passages(ids: list[str]) -> dict[str, str]:
    wanted = set(ids)
    lines = {}
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in wanted:
            lines[row["source_line"]] = row["id"]
    bodies = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in lines:
                bodies[lines[index]] = json.loads(line)["content"]
    return {doc_id: " ".join(bodies[doc_id].split()[:700]) for doc_id in ids}


def bad_number(statement: str, evidence: str) -> str | None:
    evidence_numbers = set(numbers(evidence))
    for number in numbers(statement):
        if number in evidence_numbers:
            continue
        longer = [item for item in evidence_numbers if number and (item.endswith(number) or item.startswith(number)) and item != number]
        if longer:
            return "split_number"
        return "unsupported_number"
    return None


def classify(statement: str, evidence: str) -> tuple[str, str]:
    text = (statement or "").strip()
    if not text or text in {"REJECT", "null"}:
        return "uncertain", "empty_or_rejected"
    if not text.endswith((".", "?", '"', "”")):
        return "uncertain", "not_a_finished_sentence"
    problem = bad_number(text, evidence)
    if problem:
        return "incorrect", problem
    source = norm(evidence)
    output = norm(text)
    if source.rstrip().endswith("?") and not output.rstrip().endswith("?"):
        return "incorrect", "question_became_assertion"
    if re.search(r"\b(?:not|never|no|n't)\b", source, re.IGNORECASE) and not re.search(r"\b(?:not|never|no|n't)\b", output, re.IGNORECASE):
        return "incorrect", "dropped_negation"
    overlap = tokens(text) & tokens(evidence)
    union = tokens(text) | tokens(evidence)
    jaccard = len(overlap) / len(union) if union else 0
    if RHETORIC_RE.search(text) or jaccard >= 0.72:
        return "styled", "author_wording_or_rhetoric"
    return "needs_reading", "numbers_match_and_wording_changed"


def main() -> None:
    sample = json.loads((OLD / "metrics/audit_sample.json").read_text(encoding="utf-8"))
    passages = load_passages(sample["ids"])
    rows = []

    def add(method: str, doc_id: str, statement: str, evidence: str, provenance: str) -> None:
        label, reason = classify(statement, evidence)
        rows.append({
            "method": method,
            "id": doc_id,
            "statement": statement,
            "evidence": evidence[:500],
            "label": label,
            "reason": reason,
            "provenance": provenance,
        })

    for name in ("audit_extractions_attempt1.jsonl", "audit_extractions_attempt2.jsonl", "audit_extractions_attempt3.jsonl"):
        for line in (OLD / "raw" / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            statements = row.get("statements") or []
            if not statements:
                add(name, row["id"], "", passages[row["id"]], row.get("parse_status") or "unparsed")
                continue
            for statement in statements:
                add(name, row["id"], str(statement), passages[row["id"]], "document_json")
    for line in (OLD / "raw/source_grounded_audit.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for item in row["statements"]:
            add("source_grounded", row["id"], item["statement"], item["span"], "span")
    for line in (OLD / "raw/claim_pipeline_audit.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for item in row["statements"]:
            add("claim_pipeline", row["id"], item["statement"], item["span"], "span")
    for name in ("config_a.jsonl", "config_b.jsonl"):
        for line in (QWEN / "raw" / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            statement = row["output"]
            if name == "config_b.jsonl":
                start, end = statement.find("{"), statement.rfind("}")
                try:
                    obj = json.loads(statement[start:end + 1])
                    statement = str(obj.get("statement", ""))
                except json.JSONDecodeError:
                    statement = statement
            else:
                statement = statement.splitlines()[0].strip() if statement else ""
            add(name, row["id"], statement, row["sentence"], "sentence")
    out = EXP / "metrics" / "statement_labels.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    counts = {}
    for row in rows:
        counts.setdefault(row["method"], {})
        counts[row["method"]][row["label"]] = counts[row["method"]].get(row["label"], 0) + 1
    print("rows", len(rows))
    for method, item in counts.items():
        print(method, item)
    reading = [row for row in rows if row["label"] == "needs_reading"]
    (EXP / "metrics" / "needs_reading.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in reading), encoding="utf-8")
    print("needs_reading", len(reading))


if __name__ == "__main__":
    main()
