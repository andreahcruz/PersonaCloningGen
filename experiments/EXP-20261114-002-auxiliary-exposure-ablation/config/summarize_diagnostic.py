"""Print stored diagnostic answers. Does not generate."""
import json
import re
from pathlib import Path

R = Path(__file__).resolve().parents[1]
rows = json.loads((R / "metrics/diagnostic.json").read_text(encoding="utf-8"))["rows"]
for row in rows:
    text = row.get("answer") or ""
    flags = []
    if re.search(r"\bso i had\b", text, re.I):
        flags.append("so_i_had")
    if re.search(r"echosign|adobe sign", text, re.I):
        flags.append("echosign")
    if re.search(r"\badobe\b", text, re.I):
        flags.append("adobe")
    print(row["arm"], row["id"], row.get("word_count"), ",".join(flags) or "-", " ".join(text.split()[:18]))
