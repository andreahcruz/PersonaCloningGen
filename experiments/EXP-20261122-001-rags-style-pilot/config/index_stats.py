import json
from pathlib import Path
import torch

payload = json.loads(Path("experiments/EXP-20261122-001-rags-style-pilot/raw/style_index.json").read_text(encoding="utf-8"))
scores = torch.tensor([row["centroid_cosine"] for row in payload["records"]])
print("n", len(scores), "min", float(scores.min()), "p10", float(scores.quantile(0.1)), "median", float(scores.median()), "max", float(scores.max()))
vecs = torch.tensor([row["vector"] for row in payload["records"][:8]])
print("pair01", float(torch.nn.functional.cosine_similarity(vecs[0], vecs[1], dim=0)))
print("top", [(row["id"], round(row["cosine"], 4), row["title"][:80]) for row in payload["top"]])
