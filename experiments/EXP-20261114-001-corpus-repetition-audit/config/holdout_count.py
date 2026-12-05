"""Count visits whose source document mentions EchoSign or Adobe Sign."""
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CONTROL = REPO / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
ADMITTED = REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
pattern = re.compile(r"echosign|adobe sign", re.I)


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    admitted = {row["id"]: row for row in read_jsonl(ADMITTED)}
    hits = Counter()
    docs = set()
    tokens = 0
    for row in read_jsonl(CONTROL)[:4000]:
        doc = admitted.get(row.get("source_document_id") or "")
        body = (doc or {}).get("body") or row.get("output") or ""
        if pattern.search(body):
            task = row["task"] if row["task"] != "complete_short" else row["source"]
            hits[task] += 1
            docs.add(row.get("source_document_id"))
            tokens += int(row.get("supervised_tokens") or 0)
    print(dict(hits), "docs", len(docs), "tokens", tokens)


if __name__ == "__main__":
    main()
