"""Calibrate the paper's length-penalized reward before any policy update."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
STYLE_VECTOR = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/metrics/style_vector.pt"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
STYLE_ID = "AnnaWegmann/Style-Embedding"
STYLE_REVISION = "d7d0f5ca829316a8f5695e49dfce80b86db5e76c"
OFF_TOPIC = (
    "The municipal water plant replaced two pumps after a routine inspection. "
    "Engineers said the work finished on Thursday and the reservoir level stayed within its normal band. "
    "No neighborhoods lost service during the change."
)


def embed(model, tokenizer, text: str, device: str) -> torch.Tensor:
    encoded = tokenizer(text if text.strip() else " ", truncation=True, max_length=256, return_tensors="pt").to(device)
    with torch.inference_mode():
        hidden = model(**encoded).last_hidden_state
    mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    vector = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return F.normalize(vector.squeeze(0), dim=0)


def reward(toward: float, source_tokens: int, output_tokens: int) -> float:
    if output_tokens < 1:
        return -1000.0
    ratio = min(source_tokens, output_tokens) / max(source_tokens, output_tokens)
    penalty = math.exp(1 - ratio) ** 0.5 - 1
    return toward - penalty


def main() -> None:
    device = "cuda"
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()][:16]
    target = torch.load(STYLE_VECTOR, map_location="cpu", weights_only=True)["style"].to(device)
    target = F.normalize(target, dim=0)
    llama = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    style_tokenizer = AutoTokenizer.from_pretrained(STYLE_ID, revision=STYLE_REVISION, local_files_only=True)
    style_model = AutoModel.from_pretrained(STYLE_ID, revision=STYLE_REVISION, local_files_only=True).to(device).eval()
    groups = {
        "authentic": [row["target"] for row in rows],
        "fragment": [" ".join(row["target"].split()[:3]) for row in rows],
        "punctuation": ["!!! ??? ... — — —"] * len(rows),
        "repeated": [" ".join(["really"] * 40)] * len(rows),
        "duplicate": [row["target"] for row in rows],
        "paraphrase": [row["paraphrase"] for row in rows],
        "off_topic": [OFF_TOPIC] * len(rows),
    }
    summary = {}
    for name, texts in groups.items():
        scores = []
        for row, text in zip(rows, texts):
            vector = embed(style_model, style_tokenizer, text, device)
            source = embed(style_model, style_tokenizer, row["paraphrase"], device)
            toward = float(torch.dot(vector, target))
            del source
            source_tokens = len(llama(row["paraphrase"], add_special_tokens=False)["input_ids"])
            output_tokens = len(llama(text, add_special_tokens=False)["input_ids"]) if text.strip() else 0
            scores.append(reward(toward, source_tokens, output_tokens))
        summary[name] = round(sum(scores) / len(scores), 4)
        print(name, summary[name], flush=True)
    passed = (
        summary["authentic"] > summary["fragment"]
        and summary["authentic"] > summary["punctuation"]
        and summary["authentic"] > summary["repeated"]
    )
    report = {"groups": summary, "passed": passed, "formula": "T - (LP^0.5 - 1)", "alpha": 0.5}
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not passed:
        raise SystemExit("length-penalized reward still prefers a degenerate control")


if __name__ == "__main__":
    main()
