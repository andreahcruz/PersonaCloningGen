import json
from pathlib import Path
for line in (Path(__file__).resolve().parents[1] / "raw" / "known_case_outcomes.jsonl").open(encoding="utf-8"):
    row = json.loads(line)
    if row["source_document_id"] == "x:10049":
        for attempt in row["attempts"]:
            print(attempt.get("repairs_before"), attempt.get("route"), attempt.get("topic"), attempt.get("stage_reasons"))
