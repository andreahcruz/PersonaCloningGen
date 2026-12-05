"""Search arXiv for the method names that were missing locally. Saves titles only."""
import json
import urllib.parse
import urllib.request
from pathlib import Path

queries = {
    "EDITORS": 'ti:"Know Your Style"',
    "AuthorMix": "ti:AuthorMix",
    "GLASS": 'ti:"GLASS" AND all:LLM',
    "DSPA": "ti:DSPA",
    "LOGIC": 'ti:"LOGIC:"',
    "PerFine": "all:PerFine",
    "eliciting": 'ti:"Style-Eliciting Prompts"',
    "critique": 'ti:"Critique-Post-Edit"',
    "steer": 'ti:"Predicting Steering Vectors"',
}
out = []
for name, query in queries.items():
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
        "search_query": query,
        "start": 0,
        "max_results": 5,
    })
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            body = response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        out.append({"query": name, "error": type(exc).__name__})
        continue
    titles = []
    for chunk in body.split("<entry>")[1:]:
        title = chunk.split("<title>")[1].split("</title>")[0]
        title = " ".join(title.split())
        arxiv_id = ""
        if "<id>" in chunk:
            arxiv_id = chunk.split("<id>")[1].split("</id>")[0].strip()
        titles.append({"title": title, "id": arxiv_id})
    out.append({"query": name, "hits": titles})
Path("research_campaign/raw/arxiv_hits.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2)[:4000])
