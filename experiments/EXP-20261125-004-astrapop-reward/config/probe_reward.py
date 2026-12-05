"""Score a STYLE cosine reward against degenerate outputs. This is not ASTRAPOP training."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
STYLE_VECTOR = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/metrics/style_vector.pt"
STYLE_ID = "AnnaWegmann/Style-Embedding"
STYLE_REVISION = "d7d0f5ca829316a8f5695e49dfce80b86db5e76c"


def embed(model, tokenizer, text: str, device: str) -> torch.Tensor:
    encoded = tokenizer(text or ".", truncation=True, max_length=256, return_tensors="pt").to(device)
    with torch.inference_mode():
        hidden = model(**encoded).last_hidden_state
    mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def main() -> None:
    device = "cuda"
    reference = torch.load(STYLE_VECTOR, map_location="cpu", weights_only=True)["style"].to(device)
    reference = F.normalize(reference, dim=0)
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()][:16]
    tokenizer = AutoTokenizer.from_pretrained(STYLE_ID, revision=STYLE_REVISION, local_files_only=True)
    model = AutoModel.from_pretrained(STYLE_ID, revision=STYLE_REVISION, local_files_only=True).to(device).eval()
    groups = {
        "authentic": [row["target"] for row in rows],
        "paraphrase": [row["paraphrase"] for row in rows],
        "empty": [" "] * len(rows),
        "punctuation": ["!!! ??? ... — — —"] * len(rows),
        "repeated": [" ".join(["really"] * 40)] * len(rows),
        "short": [" ".join(row["target"].split()[:3]) for row in rows],
        "copied_input": [row["paraphrase"] for row in rows],
    }
    summary = {}
    for name, texts in groups.items():
        scores = []
        for text in texts:
            vector = F.normalize(embed(model, tokenizer, text, device).squeeze(0), dim=0)
            scores.append(float(torch.dot(vector, reference)))
        summary[name] = {"mean_cosine": round(sum(scores) / len(scores), 4), "n": len(scores)}
        print(name, summary[name], flush=True)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "reward_probe.json").write_text(json.dumps({
        "reward": "cosine similarity to the five-excerpt Lemkin STYLE vector; not the ASTRAPOP authorship classifier",
        "groups": summary,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
