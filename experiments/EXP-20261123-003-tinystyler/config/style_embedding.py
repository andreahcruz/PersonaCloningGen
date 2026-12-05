"""Load the published STYLE encoder and check its vectors on train text only."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

EXP = Path(__file__).resolve().parents[1]
MODEL_ID = "AnnaWegmann/Style-Embedding"
REVISION = "d7d0f5ca829316a8f5695e49dfce80b86db5e76c"


def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1)
    return summed / counts


def embed(model, tokenizer, text: str) -> torch.Tensor:
    encoded = tokenizer(text, truncation=True, max_length=512, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        hidden = model(**encoded).last_hidden_state
    vector = mean_pool(hidden, encoded["attention_mask"])[0]
    return vector / vector.norm().clamp_min(1e-8)


def main() -> None:
    sample = json.loads((EXP / "metrics" / "audit_sample.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (EXP / "raw" / "pegasus_audit.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if [row["id"] for row in rows] != sample["ids"]:
        raise SystemExit("paraphrase file does not match the frozen sample")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    model.to("cuda").eval()
    spans = [embed(model, tokenizer, row["span"]) for row in rows]
    repeats = [embed(model, tokenizer, row["span"]) for row in rows]
    same = torch.stack([torch.dot(left, right) for left, right in zip(spans, repeats)])
    off = []
    for index, left in enumerate(spans):
        for other in spans[index + 1:]:
            off.append(torch.dot(left, other))
    off = torch.stack(off)
    report = {
        "model": MODEL_ID,
        "revision": REVISION,
        "dimension": int(spans[0].shape[0]),
        "pooling": "mean token, then L2 norm for the cosine check only",
        "same_document_cosine_min": float(same.min()),
        "cross_document_cosine_mean": float(off.mean()),
        "cross_document_cosine_max": float(off.max()),
        "normalization_module": False,
        "evaluation_bodies_used": False,
    }
    path = EXP / "metrics" / "style_embedding.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["dimension"] != 768 or report["same_document_cosine_min"] < 0.999:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
