"""Say why three prior accepts were not reused."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_review_batch as batch

kept = []
norms = []
groups = {}
for row in batch.read_jsonl(batch.REUSED):
    if row.get("verifier_decision") != "ACCEPT":
        continue
    if row.get("content_class") not in batch.CLASSES[row["source"]]:
        print("class", row["source_document_id"], row.get("content_class"))
        continue
    if row.get("split") != "train":
        print("split", row["source_document_id"], row.get("split"))
        continue
    reason = None
    if row["group_id"] in groups:
        reason = "same family as " + groups[row["group_id"]]
    elif batch.too_close(row["body"], norms):
        reason = "near-duplicate"
    if reason and len([item for item in kept if item["platform"] == row["source"]]) < batch.TARGETS[row["source"]]:
        print(row["source_document_id"], reason)
        continue
    if reason:
        continue
    kept.append({"platform": row["source"], "id": row["source_document_id"]})
    groups[row["group_id"]] = row["source_document_id"]
    norms.append(batch.norm_body(row["body"]))
