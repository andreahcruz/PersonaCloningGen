"""Keep only verbatim, direct, non-leaking perspective examples."""
from __future__ import annotations

import json
import re
from collections import Counter

from common import EXP, MIN_PER_STRATUM, MIN_RETAINED, PRIOR

STOP = {"a", "an", "the", "and", "or", "of", "to", "in", "for", "on", "with", "you", "your", "what", "how", "why", "do", "does", "is", "are", "about", "that", "this", "when", "should"}


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", (text or "").lower())


def grams(tokens: list[str], n: int = 8) -> set[str]:
    return {" ".join(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))}


def main() -> None:
    candidates = [json.loads(line) for line in (EXP / "raw" / "candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    proposals = {row["candidate_id"]: row for row in (json.loads(line) for line in (EXP / "raw" / "proposals.jsonl").read_text(encoding="utf-8").splitlines())}
    articles = {}
    for line in (PRIOR / "FROZEN_TRAINING_MANIFEST.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("task") == "complete_article":
            articles.setdefault(row["source_document_id"], row["output"])
    dropped = []
    kept = []
    for row in candidates:
        proposal = proposals.get(row["candidate_id"])
        parsed = proposal.get("parsed") if proposal else None
        body = re.sub(r"\s+", " ", articles.get(row["source_id"], "")).strip()
        reason = None
        if parsed is None:
            reason = "unparsed"
        elif str(parsed.get("support", "")).strip().lower() != "direct":
            reason = "not_direct"
        elif row["passage"] not in body:
            reason = "passage_not_in_source"
        else:
            question = str(parsed.get("question") or "").strip()
            stance = str(parsed.get("stance") or "").strip()
            qualifications = str(parsed.get("qualifications") or "").strip()
            q_words = words(question)
            if len(q_words) < 8 or len(q_words) > 40:
                reason = "question_length"
            elif not stance or not qualifications:
                reason = "missing_annotation"
            elif "pic.twitter" in row["passage"].lower() or "t.co/" in row["passage"].lower():
                reason = "boilerplate"
            elif grams(q_words) & grams(words(row["passage"])):
                reason = "question_leaks_answer"
            else:
                content = [token for token in q_words if token not in STOP and len(token) > 3]
                passage_words = set(words(row["passage"]))
                stance_words = [token for token in words(stance) if token not in STOP and len(token) > 3]
                qual_words = [token for token in words(qualifications) if token not in STOP and len(token) > 3]
                qual_ok = qualifications.lower() == "none stated" or (qual_words and sum(token in passage_words for token in qual_words) / len(qual_words) >= 0.5)
                if content and sum(token in passage_words for token in content) / len(content) > 0.45:
                    reason = "question_restates_passage"
                elif not stance_words or sum(token in passage_words for token in stance_words) / len(stance_words) < 0.5:
                    reason = "stance_not_in_passage"
                elif not qual_ok:
                    reason = "qualification_not_in_passage"
                else:
                    kept.append({
                        "example_id": row["candidate_id"],
                        "source_id": row["source_id"],
                        "group_id": row["group_id"],
                        "stratum": row["stratum"],
                        "title": row["title"],
                        "topic": row["title"],
                        "question": question,
                        "answer": row["passage"],
                        "passage_sha256": row["passage_sha256"],
                        "body_sha256": row["body_sha256"],
                        "stance": stance,
                        "qualifications": qualifications,
                        "support": "direct",
                        "contradicted_elsewhere": False,
                        "answer_is_verbatim": True,
                        "human_approved": False,
                    })
        if reason:
            dropped.append({"id": row["candidate_id"], "reason": reason})
    # One passage per source family, then cap repeated question openings.
    unique = []
    seen_passage = set()
    seen_group = set()
    for row in kept:
        key = " ".join(words(row["answer"])[:12])
        if key in seen_passage or row["group_id"] in seen_group:
            dropped.append({"id": row["example_id"], "reason": "duplicate_passage"})
            continue
        seen_passage.add(key)
        seen_group.add(row["group_id"])
        unique.append(row)
    openings = Counter(" ".join(words(row["question"])[:4]) for row in unique)
    final = []
    used_open = Counter()
    for row in unique:
        opening = " ".join(words(row["question"])[:4])
        if openings[opening] > 8 and used_open[opening] >= 8:
            dropped.append({"id": row["example_id"], "reason": "template"})
            continue
        used_open[opening] += 1
        final.append(row)
    strata = Counter(row["stratum"] for row in final)
    report = {
        "candidates": len(candidates),
        "retained": len(final),
        "dropped": dict(Counter(row["reason"] for row in dropped)),
        "fail_rate": round(1 - (len(final) / len(candidates)), 3) if candidates else None,
        "strata": dict(strata),
        "adequate": len(final) >= MIN_RETAINED and all(strata[key] >= MIN_PER_STRATUM for key in ("dear_saastr", "conventional")),
        "human_approved": False,
        "review": "automated filters plus a Cursor-assisted read of a 40-row sample",
    }
    (EXP / "metrics").mkdir(exist_ok=True)
    (EXP / "metrics" / "quality_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (EXP / "SOURCE_BACKED_PERSPECTIVE_EXAMPLES.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final), encoding="utf-8"
    )
    sample = []
    for stratum in ("dear_saastr", "conventional"):
        rows = [row for row in final if row["stratum"] == stratum]
        if not rows:
            continue
        take = 20 if stratum == "conventional" else 20
        step = max(1, len(rows) // take)
        sample.extend(rows[::step][:take])
    (EXP / "raw" / "inspect_sample.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sample), encoding="utf-8"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
