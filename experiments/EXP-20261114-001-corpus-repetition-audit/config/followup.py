"""Follow-up counts for openings, anecdote documents, and endings."""
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CONTROL = REPO / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
ADMITTED = REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm(text):
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def main():
    train = read_jsonl(CONTROL)[:4000]
    admitted = {row["id"]: row for row in read_jsonl(ADMITTED)}
    starts = Counter()
    so_docs = []
    for row in train:
        text = row.get("output") or ""
        if re.search(r"\bso i had\b", text, re.I):
            so_docs.append({
                "id": row["id"],
                "task": row["task"],
                "source": row["source"],
                "source_document_id": row.get("source_document_id"),
                "supervised_tokens": row.get("supervised_tokens"),
                "opening": " ".join(text.split()[:24]),
            })
        if row["source"] in {"x", "linkedin"}:
            starts[(row["source"], " ".join(text.split()[:8]).lower())] += 1
    print("SO_I_HAD_ROWS")
    print(json.dumps(so_docs, indent=2))
    print("SOCIAL_OPENINGS")
    for key, count in starts.most_common(12):
        print(count, key)
    blogs = [row for row in admitted.values() if row.get("source") == "blog" and row.get("split") == "train"]
    endchar = Counter((row.get("body") or "").rstrip()[-1:] for row in blogs)
    print("ENDCHAR", dict(endchar.most_common(8)))
    groups = {}
    for row in blogs:
        groups.setdefault(norm(row.get("body") or ""), []).append(row["id"])
    print("EXACT")
    for ids in groups.values():
        if len(ids) > 1:
            print(ids, "words", len(norm(admitted[ids[0]].get("body") or "").split()))
    # shared first 500 chars
    pref = {}
    for row in blogs:
        pref.setdefault(norm(row.get("body") or "")[:500], []).append(row["id"])
    print("PREFIX")
    for ids in pref.values():
        if len(set(ids)) > 1:
            print(ids)


if __name__ == "__main__":
    main()
