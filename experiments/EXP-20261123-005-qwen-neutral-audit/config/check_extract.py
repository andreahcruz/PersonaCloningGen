"""Apply the preregistered checks. This does not accept a document by itself."""
from __future__ import annotations

import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
DIGIT_RE = re.compile(r"\d+")
HEDGE_RE = re.compile(r"\b(?:might|maybe|perhaps|I think|I believe|seems|could)\b", re.IGNORECASE)
CAUSE_RE = re.compile(r"\b(?:because|therefore|caused|led to)\b", re.IGNORECASE)
NEGATION_RE = re.compile(r"n't|\b(?:not|never|no)\b", re.IGNORECASE)
QUOTE_RE = re.compile(r"[\"“”]")
RHETORIC_RE = re.compile(r"\b(?:folks|gonna|wanna)\b|!", re.IGNORECASE)
QUOTED_SPAN_RE = re.compile(r"[\"“]([^\"”]{3,})[\"”]")


def digits(text: str) -> set[str]:
    return set(DIGIT_RE.findall(text.replace(",", "")))


def problems(row: dict, statement: str, evidence: str | None) -> list[str]:
    sentence = row["sentence"]
    found = []
    if statement.strip() == "REJECT":
        return ["model_rejected"]
    if digits(statement) - digits(sentence):
        found.append("added_number")
    if sentence.rstrip().endswith("?") and not statement.rstrip().endswith("?"):
        found.append("question_became_assertion")
    for label, pattern in (("hedge", HEDGE_RE), ("cause", CAUSE_RE), ("negation", NEGATION_RE)):
        if pattern.search(sentence) and not pattern.search(statement):
            found.append("dropped_" + label)
    quoted = QUOTED_SPAN_RE.findall(sentence)
    if quoted and not any(part in statement for part in quoted):
        found.append("dropped_quotation")
    if RHETORIC_RE.search(statement):
        found.append("rhetoric")
    if "Jason Lemkin" in statement and "Lemkin" not in sentence and "Jason" not in sentence:
        found.append("added_lemkin")
    if row["id"] == "blog:1" and "Lemkin" in statement and ("Shalin" in sentence or "HappyFox" in sentence):
        found.append("guest_transfer")
    if evidence is not None and evidence not in sentence:
        found.append("evidence_not_substring")
    if evidence is not None and digits(statement) - digits(evidence):
        found.append("statement_number_outside_evidence")
    return found


def parse_b(text: str) -> tuple[str, str | None]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        return text, None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return text, None
    return str(obj.get("statement", "")), str(obj.get("evidence", ""))


def main() -> None:
    summary = {}
    for name in ("config_a", "config_b"):
        rows = [json.loads(line) for line in (EXP / "raw" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        by_doc = {}
        for row in rows:
            if name == "config_b":
                statement, evidence = parse_b(row["output"])
            else:
                statement, evidence = row["output"].splitlines()[0].strip(), None
            row_problems = problems(row, statement, evidence)
            by_doc.setdefault(row["id"], []).append({"statement": statement, "problems": row_problems})
        summary[name] = {
            doc_id: {
                "kept": sum(not item["problems"] for item in items),
                "total": len(items),
                "problem_counts": {},
            }
            for doc_id, items in by_doc.items()
        }
        for doc_id, items in by_doc.items():
            counts = summary[name][doc_id]["problem_counts"]
            for item in items:
                for problem in item["problems"] or ["clear_automatic"]:
                    counts[problem] = counts.get(problem, 0) + 1
        print(name)
        for doc_id, item in summary[name].items():
            print(doc_id, "kept", item["kept"], "of", item["total"], item["problem_counts"])
    (EXP / "metrics" / "automatic_checks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
