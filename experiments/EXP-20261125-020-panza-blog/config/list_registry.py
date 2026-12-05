import json
from pathlib import Path

rows = json.loads(Path("research_campaign/METHOD_REGISTRY.json").read_text(encoding="utf-8"))["methods"]
print(len(rows))
for row in rows:
    text = (row.get("existing_run") or "").replace("\n", " ")
    print(f"{row['id']}\t{row['status']}\t{row['name']}\t{text[:220]}")
