import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
rows = [
    json.loads(line)
    for line in (root / "raw" / "x_rescore.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
finalist = {row["id"]: row for row in rows if row["collection"] == "latest_finalist_c00_x"}
notes = {
    item["id"]: item
    for item in json.loads((root / "raw" / "x_supplemental_topic.json").read_text(encoding="utf-8"))
}
out = []
for key, note in notes.items():
    row = finalist[key]
    lexical_pass = row["lexical_topic_pass"]
    semantic_direct = note["supplemental_code"] == "direct"
    out.append(
        {
            "id": key,
            "instruction": row["prompt"],
            "expected_topic": row["prompt"].split("about: ", 1)[-1],
            "generated_post": row["text"],
            "lexical_hits": row["topic_hits"],
            "lexical_topic_pass": lexical_pass,
            "supplemental_semantic_code": note["supplemental_code"],
            "historical_semantic_code": None,
            "addresses_topic": note["addresses_topic"],
            "characters": row["characters"],
            "substantive_complete": row["substantive_complete"],
            "platform_ok": row["platform_ok"],
            "lexical_joint": row["lexical_joint"],
            "disagreement": lexical_pass != semantic_direct,
            "explanation": note["note"],
            "reader": "supplemental, this analysis session, not the EXP-20261203-001 reader, not blinded",
        }
    )
(root / "raw" / "x_evaluator_disagreements.json").write_text(
    json.dumps(out, indent=2), encoding="utf-8"
)
print(len(out), sum(1 for item in out if item["disagreement"]))
