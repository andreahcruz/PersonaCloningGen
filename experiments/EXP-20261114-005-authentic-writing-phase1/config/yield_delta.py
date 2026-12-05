import json
from pathlib import Path

out = Path(r"experiments/EXP-20261114-005-authentic-writing-phase1")
unsafe = {"x-006", "x-017", "x-032", "x-045", "x-046", "x-055", "x-067", "x-072", "x-077"}
pointer = {"x-004", "x-016", "x-018", "x-024", "x-035", "x-047", "x-068", "x-069", "x-076", "x-090"}
weak = {"linkedin-003", "linkedin-012", "linkedin-066", "linkedin-085"}
promo = {
    "linkedin-004", "linkedin-025", "linkedin-028", "linkedin-030", "linkedin-032",
    "linkedin-050", "linkedin-051", "linkedin-052", "linkedin-061", "linkedin-063",
    "linkedin-076", "linkedin-086", "linkedin-090",
}


def load(name):
    rows = {}
    for line in (out / name).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["pilot_id"]] = row
    return rows


old, new = load("SOCIAL_LABEL_PILOT.jsonl"), load("SOCIAL_LABEL_PILOT_RERUN.jsonl")
x_suitable = [
    key for key, row in old.items()
    if key.startswith("x-") and not row["abstain"] and key not in unsafe and key not in pointer
]
print("v1 x suitable", len(x_suitable))
print("those now abstain", [key for key in x_suitable if new[key]["abstain"]])
print("v1 abstain now labeled", [
    key for key, row in old.items() if row["abstain"] and not new[key]["abstain"]
])
li_suitable = [
    key for key, row in old.items()
    if key.startswith("linkedin-") and not row["abstain"] and key not in weak and key not in promo
]
print("v1 li suitable", len(li_suitable))
print("those now abstain", [key for key in li_suitable if new[key]["abstain"]])
print("promo now abstain", [key for key in sorted(promo) if new[key]["abstain"]])
print("promo still labeled", [key for key in sorted(promo) if not new[key]["abstain"]])
print("pointer now abstain", [key for key in sorted(pointer) if new[key]["abstain"]])
print("pointer still labeled", [key for key in sorted(pointer) if not new[key]["abstain"]])
