import json
from pathlib import Path

base = Path("experiments/EXP-20261115-002-style-eligibility-audit/raw")
x = {row["source_id"]: row for row in json.loads((base / "short_x_candidates.json").read_text(encoding="utf-8"))}
li = {
    row["source_id"]: row
    for row in json.loads((base / "short_linkedin_candidates.json").read_text(encoding="utf-8"))
}
# Candidates file is a sample, not the full below-floor set. Pull exact rows from a rescan if missing.
need_x = [
    "x:11492",
    "x:14280",
    "x:1049",
    "x:8455",
    "x:9634",
    "x:995",
    "x:15699",
    "x:11405",
    "x:5554",
    "x:18093",
    "x:22954",
    "x:16022",
    "x:22899",
    "x:318",
    "x:3489",
    "x:2701",
    "x:15014",
]
need_li = [
    "linkedin:1197",
    "linkedin:266",
    "linkedin:1586",
    "linkedin:988",
    "linkedin:810",
    "linkedin:1244",
    "linkedin:1533",
    "linkedin:100",
    "linkedin:1278",
    "linkedin:1989",
    "linkedin:1951",
    "linkedin:1880",
    "linkedin:1551",
    "linkedin:1955",
    "linkedin:1048",
    "linkedin:1614",
]
missing = [item for item in need_x if item not in x] + [item for item in need_li if item not in li]
print("missing from candidate sample", missing)
out = []
for key in need_x + need_li:
    row = x.get(key) or li.get(key)
    if not row:
        continue
    out.append("=" * 20 + " " + key)
    out.append(
        f"words={row['words']} tokens={row['body_tokens']} authorship={row['authorship']} rule={row['authorship_rule']} bucket={row['bucket']}"
    )
    out.append(row["text"])
(base / "chosen_short.txt").write_text("\n".join(out), encoding="utf-8")
print("wrote", len(out))
