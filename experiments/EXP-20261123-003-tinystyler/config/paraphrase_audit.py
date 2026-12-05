"""Paraphrase the frozen audit spans with the published PEGASUS model.

Decoding follows Appendix A.1.2. The seed is a local addition so the audit can be repeated.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import PegasusForConditionalGeneration, PegasusTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
MODEL_ID = "tuner007/pegasus_paraphrase"
REVISION = "0159e2949ca73657a2f1329898f51b7bb53b9ab2"
TOKEN_CAP = 60
MAX_NEW = 60
SEED = 298


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    sample = json.loads((EXP / "metrics" / "audit_sample.json").read_text(encoding="utf-8"))
    wanted = set(sample["ids"])
    meta = {}
    for row in iter_jsonl(SEQUENCES):
        if row["id"] in wanted:
            meta[row["id"]] = row
    needed = {row["source_line"]: row["id"] for row in meta.values()}
    bodies = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                bodies[needed[index]] = json.loads(line)["content"]
    tokenizer = PegasusTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    model = PegasusForConditionalGeneration.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    model.to("cuda").eval()
    torch.manual_seed(SEED)
    out = EXP / "raw" / "pegasus_audit.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for doc_id in sample["ids"]:
            encoded = tokenizer(bodies[doc_id], truncation=True, max_length=TOKEN_CAP, return_tensors="pt")
            span = tokenizer.decode(encoded["input_ids"][0], skip_special_tokens=True)
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    do_sample=True,
                    top_p=0.80,
                    temperature=1.5,
                    num_beams=8,
                    max_new_tokens=MAX_NEW,
                )
            paraphrase = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
            record = {
                "id": doc_id,
                "title": meta[doc_id].get("title"),
                "split": meta[doc_id].get("split"),
                "source_tokens": int(encoded["input_ids"].shape[1]),
                "span": span,
                "paraphrase": paraphrase,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(doc_id, record["source_tokens"], len(paraphrase.split()), flush=True)


if __name__ == "__main__":
    main()
