"""Apply the frozen automatic checks and print statements for reading."""
import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "raw" / "audit_extractions_attempt3.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
SEQUENCES = Path(__file__).resolve().parents[3] / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = Path(__file__).resolve().parents[3] / "data/cleaned/jasonlemkin_blog.jsonl"
wanted = {row["id"] for row in rows}
lines = {}
with SEQUENCES.open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in wanted:
            lines[row["source_line"]] = row["id"]
passages = {}
with CLEAN.open(encoding="utf-8") as handle:
    for index, line in enumerate(handle, start=1):
        if index in lines:
            passages[lines[index]] = " ".join(json.loads(line)["content"].split()[:700])


def digits(text: str) -> list[str]:
    return [item.replace(",", "") for item in re.findall(r"\d[\d,\.]*", text)]


for row in rows:
    print("\n====", row["id"], row["parse_status"], row.get("title"))
    passage = passages[row["id"]]
    if not row["statements"]:
        print(row["raw"][:500])
        continue
    for statement in row["statements"]:
        missing = [item for item in digits(statement) if item not in digits(passage) and item.rstrip(".") not in "".join(digits(passage))]
        # Compare each number's digit string against the passage text with commas removed.
        passage_digits = passage.replace(",", "")
        missing = [item for item in digits(statement) if item.rstrip(".") not in passage_digits]
        speaker = "Jason Lemkin" in statement and "Lemkin" not in passage and "Jason" not in passage
        flags = []
        if missing:
            flags.append("number:" + ",".join(missing))
        if speaker:
            flags.append("invented_speaker")
        print("-", statement)
        if flags:
            print("  REJECT", "; ".join(flags))
