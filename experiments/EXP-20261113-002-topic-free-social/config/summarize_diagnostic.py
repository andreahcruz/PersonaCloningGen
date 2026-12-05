import json
from pathlib import Path

doc = json.loads(Path("experiments/EXP-20261113-002-topic-free-social/metrics/diagnostic.json").read_text(encoding="utf-8"))
for row in doc["rows"]:
    print(
        row["arm"], row["id"], "words", row["word_count"], "stop", row["stop_reason"],
        "early", row["early_eos"], "complete", row["completion"]["pass"],
        "format", row["format"]["pass"], "brief", row["brief_alignment"],
        "style", row["style_distance"], "persp", row["perspective_distance"],
    )
    print(row["topic"])
    print(row["answer"][:500].replace("\n", " | "))
    print("---")
