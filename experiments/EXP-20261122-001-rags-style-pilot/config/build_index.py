"""Embed admitted train-blog openings with the Wegmann RoBERTa checkpoint.

Mean pooling is the operation in the checkpoint's 1_Pooling/config.json.
No remote code is loaded. Validation and test families are excluded.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
PANEL = ROOT / "experiments/EXP-20261121-007-length-coherence/FROZEN_DIAGNOSTIC_PANEL.jsonl"
TEST = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
MODEL = Path(r"C:\Users\okevi\.cache\huggingface\hub\models--AnnaWegmann--Style-Embedding\snapshots\d7d0f5ca829316a8f5695e49dfce80b86db5e76c")
OUT = EXP / "raw" / "style_index.json"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean_pool(last_hidden, mask):
    expanded = mask.unsqueeze(-1).expand(last_hidden.size()).float()
    return torch.sum(last_hidden * expanded, 1) / torch.clamp(expanded.sum(1), min=1e-9)


def main() -> None:
    banned = {row["group_id"] for row in read_jsonl(PANEL)}
    banned |= {row["group_id"] for row in read_jsonl(TEST)}
    line_of = {}
    docs = []
    for row in read_jsonl(LEDGER):
        if row.get("source") != "blog" or row.get("split") != "train":
            continue
        if row.get("disposition") not in (None, "admitted"):
            continue
        if not row.get("group_id") or row["group_id"] in banned:
            continue
        line_of[row["id"]] = row["source_line"]
        docs.append(row)
    cleaned = {}
    for index, line in enumerate(CLEAN.read_text(encoding="utf-8").splitlines(), start=1):
        if index in set(line_of.values()):
            cleaned[index] = json.loads(line)
    records = []
    for row in docs:
        content = cleaned[line_of[row["id"]]].get("content") or ""
        words = content.split()
        if len(words) < 40:
            continue
        records.append({
            "id": row["id"],
            "group_id": row["group_id"],
            "title": row.get("title") or "",
            "opening": " ".join(words[:400]),
        })
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, local_files_only=True)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    def embed(texts: list[str]) -> torch.Tensor:
        encoded = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            hidden = model(**encoded).last_hidden_state
        return mean_pool(hidden, encoded["attention_mask"]).cpu()

    probe = ["The renewal clause belongs in the first enterprise contract.", "Usage pricing needs a floor."]
    first = embed(probe)
    second = embed(probe)
    drift = float((first - second).abs().max())
    vectors = []
    for start in range(0, len(records), 16):
        batch = [item["opening"] for item in records[start:start + 16]]
        vectors.append(embed(batch))
        print("embedded", min(start + 16, len(records)), flush=True)
    matrix = torch.cat(vectors, 0)
    centroid = matrix.mean(0)
    scores = torch.nn.functional.cosine_similarity(matrix, centroid.unsqueeze(0))
    order = torch.argsort(scores, descending=True).tolist()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_sha": "d7d0f5ca829316a8f5695e49dfce80b86db5e76c",
        "pooling": "mean_tokens",
        "max_length": 512,
        "opening_words": 400,
        "documents": len(records),
        "repeat_max_abs_diff": drift,
        "centroid": centroid.tolist(),
        "top": [
            {"id": records[index]["id"], "title": records[index]["title"], "cosine": float(scores[index])}
            for index in order[:8]
        ],
        "records": [
            {**records[index], "vector": matrix[index].tolist(), "centroid_cosine": float(scores[index])}
            for index in range(len(records))
        ],
    }
    OUT.write_text(json.dumps(payload), encoding="utf-8")
    print("docs", len(records), "drift", drift, "top", payload["top"][0]["id"], payload["top"][0]["cosine"])


if __name__ == "__main__":
    main()
