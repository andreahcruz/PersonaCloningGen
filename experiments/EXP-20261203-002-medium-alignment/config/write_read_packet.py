import json
from pathlib import Path

ROOT = Path("experiments")
PRIOR = ROOT / "EXP-20261203-001-independent-architecture-eval"
EXP = ROOT / "EXP-20261203-002-medium-alignment"
review = {
    (row["adapter"], row["arm"], row["key"]): row
    for row in (json.loads(line) for line in (EXP / "metrics/fulltext_blog_review.jsonl").open(encoding="utf-8"))
}
sample = {row["key"]: row for row in json.loads((PRIOR / "INDEPENDENT_SAMPLE_MANIFEST.json").read_text(encoding="utf-8"))["requests"]}
wanted = []
for row in review.values():
    if row["arm"] not in "ABC":
        continue
    if row["original_topic"] != "direct" or row["title_hits_by_third"][1] == 0 or row["max_repeated_8gram"] >= 3:
        wanted.append(row)
answers = {}
with (PRIOR / "raw/generations.jsonl").open(encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        if row.get("medium") == "blog" and row.get("arm") in "ABC":
            answers[(row["adapter"], row["arm"], row["key"])] = row.get("answer") or ""
lines = [f"# Full-text read packet\n\nDrafts: {len(wanted)}\n"]
for row in sorted(wanted, key=lambda item: (item["key"], item["adapter"])):
    title = (sample.get(row["key"]) or {}).get("title", "")
    text = answers[(row["adapter"], row["arm"], row["key"])]
    lines.append(
        f"\n## {row['adapter']} {row['arm']} {row['key']}\n"
        f"title: {title}\n"
        f"original_topic: {row['original_topic']} original_coherence: {row['original_coherence']} "
        f"finished: {row['saved_finished']} hits: {row['title_hits_by_third']} words: {row['words']}\n\n"
        f"{text}\n"
    )
out = EXP / "metrics/fulltext_read_packet.md"
out.write_text("".join(lines), encoding="utf-8")
print(len(wanted), out.stat().st_size)
