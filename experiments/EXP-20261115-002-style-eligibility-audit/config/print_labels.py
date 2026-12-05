import json
from pathlib import Path

rows = json.loads(
    Path("experiments/EXP-20261115-002-style-eligibility-audit/raw/label_records.json").read_text(
        encoding="utf-8"
    )
)
want = {
    "x-010",
    "x-050",
    "x-075",
    "x-080",
    "x-091",
    "fresh-x-015",
    "x-001",
    "x-004",
    "x-018",
    "x-070",
    "x-006",
    "x-032",
    "x-046",
    "x-077",
    "fresh-x-010",
    "fresh-x-016",
    "fresh-x-080",
    "fresh-x-038",
    "fresh-x-088",
    "linkedin-017",
    "linkedin-012",
    "linkedin-003",
    "linkedin-085",
    "linkedin-025",
    "linkedin-050",
    "linkedin-061",
    "linkedin-004",
    "linkedin-087",
    "linkedin-099",
    "fresh-linkedin-023",
    "fresh-linkedin-002",
    "fresh-linkedin-096",
}
print("ABSTAINS")
for row in rows:
    if row["abstain"]:
        print(row["file"], row["pilot_id"], row["words"], row["abstain_rule"], (row["risks"] or [])[:2])

print("\nSELECTED")
for row in rows:
    if row["pilot_id"] not in want:
        continue
    print("=" * 40)
    print(row["file"], row["pilot_id"], row["source_id"], "words", row["words"], "tokens", row["body_tokens"])
    print("abstain", row["abstain"], "rule", row["abstain_rule"], "reliable", row["reliable"])
    print("topic:", row["topic"])
    print("angle:", row["angle"])
    print("risks:", row["risks"])
    print("ambiguity:", row["ambiguity"])
    print("BODY:")
    print(row["body"])
    print()
