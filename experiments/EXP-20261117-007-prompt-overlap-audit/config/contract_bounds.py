import hashlib
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
path = EXP / "RECOVERABLE_BLOGS.jsonl"
digest = hashlib.sha256(path.read_bytes()).hexdigest()
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
print(digest)
print("n", len(rows), "max_seq", max(row["sequence_tokens"] for row in rows), "min_seq", min(row["sequence_tokens"] for row in rows))
print("no_opening", [row["id"] for row in rows if "opening" not in row["available_tasks"]])
