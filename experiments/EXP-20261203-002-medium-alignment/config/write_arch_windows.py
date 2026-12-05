import json
from pathlib import Path

PRIOR = Path("experiments/EXP-20261203-001-independent-architecture-eval")
codes = json.loads((PRIOR / "metrics/topic_codes.json").read_text(encoding="utf-8"))
sample = {row["key"]: row for row in json.loads((PRIOR / "INDEPENDENT_SAMPLE_MANIFEST.json").read_text(encoding="utf-8"))["requests"]}
wanted = set()
for key, code in codes["exceptions"].items():
    adapter, arm, request = key.split("|")
    if "blog" in request and arm not in "ABC":
        wanted.add((adapter, arm, request, code))
answers = {}
with (PRIOR / "raw/generations.jsonl").open(encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        if row.get("medium") == "blog":
            answers[(row["adapter"], row["arm"], row["key"])] = row
lines = []
for adapter, arm, request, code in sorted(wanted):
    row = answers[(adapter, arm, request)]
    words = (row.get("answer") or "").split()
    n = len(words)
    size = max(1, n // 3)
    title = (sample.get(request) or {}).get("title", "")
    lines.append(
        f"\n## {adapter} {arm} {request} original={code} words={n} finished={row.get('finished')}\n"
        f"title: {title}\n\n"
        f"OPEN: {' '.join(words[:160])}\n\n"
        f"MID: {' '.join(words[size:size+120])}\n\n"
        f"END: {' '.join(words[-140:])}\n"
    )
out = Path("experiments/EXP-20261203-002-medium-alignment/metrics/architecture_blog_windows.md")
out.write_text("".join(lines), encoding="utf-8")
print(len(wanted), out.stat().st_size)
