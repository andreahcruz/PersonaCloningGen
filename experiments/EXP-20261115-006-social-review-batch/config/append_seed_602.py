"""Record the second X draw. Does not call the label model."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "raw" / "generation_manifest.jsonl"
ROWS = [
    ("x:3574", "model_abstain"),
    ("x:21944", "ACCEPT"),
    ("x:15222", "ACCEPT"),
    ("x:23150", "NEEDS_HUMAN_REVIEW"),
    ("x:1117", "NEEDS_HUMAN_REVIEW"),
    ("x:14553", "model_abstain"),
    ("x:10384", "ACCEPT"),
    ("x:13570", "ACCEPT"),
    ("x:1187", "REJECT"),
    ("x:1535", "ACCEPT"),
    ("x:13115", "ACCEPT"),
    ("x:21770", "ACCEPT"),
    ("x:15391", "NEEDS_HUMAN_REVIEW"),
    ("x:18546", "REJECT"),
    ("x:22062", "REJECT"),
    ("x:2536", "NEEDS_HUMAN_REVIEW"),
    ("x:18718", "ACCEPT"),
    ("x:18606", "model_abstain"),
    ("x:12616", "NEEDS_HUMAN_REVIEW"),
    ("x:22346", "NEEDS_HUMAN_REVIEW"),
    ("x:4754", "ACCEPT"),
    ("x:3414", "ACCEPT"),
    ("x:17268", "ACCEPT"),
    ("x:2953", "ACCEPT"),
    ("x:21311", "vague_topic"),
    ("x:18654", "ACCEPT"),
    ("x:141", "ACCEPT"),
]
with OUT.open("a", encoding="utf-8", newline="\n") as handle:
    for source_id, outcome in ROWS:
        handle.write(json.dumps({
            "id": source_id,
            "platform": "x",
            "seed": 602,
            "outcome": outcome,
            "stage": "extend-x-to-100",
        }) + "\n")
print("appended", len(ROWS))
