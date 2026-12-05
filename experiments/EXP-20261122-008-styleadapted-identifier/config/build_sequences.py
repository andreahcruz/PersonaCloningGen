"""Insert the StyleAdaptedLM identifier into the existing no-prefix sequences."""
from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
TOKENIZER = (
    Path.home()
    / ".cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
)
PREFIX = "Blog post written by [[Jason Lemkin]].\n"
BOS = 128000
END = 128001
LIMIT = 16384


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    prefix = tokenizer(PREFIX, add_special_tokens=False)["input_ids"]
    if not prefix or BOS in prefix or END in prefix:
        raise SystemExit("style identifier did not tokenize cleanly")
    rows = []
    over = []
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ids = row["input_ids"]
        if ids[0] != BOS or ids[-1] != END:
            raise SystemExit(f"source boundary failed for {row['id']}")
        sequence = [BOS, *prefix, *ids[1:-1], END]
        if len(sequence) > LIMIT:
            over.append({"id": row["id"], "tokens": len(sequence)})
            continue
        rows.append({
            "id": row["id"],
            "group_id": row.get("group_id"),
            "tokens": len(sequence),
            "prefix_tokens": len(prefix),
            "input_ids": sequence,
        })
    if over:
        raise SystemExit(f"{len(over)} sequences exceed {LIMIT}")
    out = EXP / "config" / "train_sequences.jsonl"
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    lengths = sorted(row["tokens"] for row in rows)
    manifest = {
        "documents": len(rows),
        "prefix": PREFIX,
        "prefix_tokens": len(prefix),
        "tokens": sum(lengths),
        "max_tokens": lengths[-1],
        "min_tokens": lengths[0],
        "at_least_8000": sum(length >= 8000 for length in lengths),
        "at_least_9000": sum(length >= 9000 for length in lengths),
        "source_sequences": str(SOURCE),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "dataset.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
