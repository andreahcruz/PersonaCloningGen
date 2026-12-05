"""Admit complete train blogs as raw base-model sequences. No download and no training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
TOKENIZER = (
    Path.home()
    / ".cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
)
BOS = 128000
END_OF_TEXT = 128001
EOT = 128009
LIMIT = 16384
KNOWN_EXCLUSIONS = {
    "blog:2126": "Third-party session roundup. Primary prose is the SaaStr Annual 2023 session list, not an essay by Jason Lemkin.",
    "blog:2998": "Third-party session roundup. Primary prose is the 2021 SaaStr Annual session list, not an essay by Jason Lemkin.",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def session_roundup(row: dict) -> str | None:
    if row["id"] in KNOWN_EXCLUSIONS:
        return KNOWN_EXCLUSIONS[row["id"]]
    title = (row.get("title") or "").lower()
    if "session" in title and ("top 10" in title or "most popular" in title):
        return "Title matches the known third-party session-roundup pattern."
    return None


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    assert tokenizer.convert_tokens_to_ids("<|begin_of_text|>") == BOS
    assert tokenizer.convert_tokens_to_ids("<|end_of_text|>") == END_OF_TEXT
    assert tokenizer.convert_tokens_to_ids("<|eot_id|>") == EOT
    rows = []
    excluded = []
    authorship = {}
    for row in read_jsonl(SOURCE):
        if row.get("source") != "blog" or row.get("split") != "train":
            continue
        authorship[row.get("authorship") or "missing"] = authorship.get(row.get("authorship") or "missing", 0) + 1
        reason = session_roundup(row)
        if reason:
            excluded.append({
                "id": row["id"],
                "title": row.get("title"),
                "group_id": row.get("group_id"),
                "source_file": row.get("source_file"),
                "source_line": row.get("source_line"),
                "authorship": row.get("authorship"),
                "authorship_rule": row.get("authorship_rule"),
                "reason": reason,
            })
            continue
        body = row.get("body")
        if not isinstance(body, str) or not body.strip():
            excluded.append({"id": row.get("id"), "reason": "missing body"})
            continue
        content = tokenizer(body, add_special_tokens=False)["input_ids"]
        sequence = [BOS, *content, END_OF_TEXT]
        if sequence[-1] != END_OF_TEXT or EOT in (sequence[0], sequence[-1]):
            raise RuntimeError(f"{row['id']} did not receive the base end-of-text boundary")
        if len(sequence) > LIMIT:
            excluded.append({"id": row["id"], "reason": "exceeds 16384", "tokens": len(sequence)})
            continue
        rows.append({
            "id": row["id"],
            "group_id": row.get("group_id"),
            "source": row.get("source"),
            "source_file": row.get("source_file"),
            "source_line": row.get("source_line"),
            "split": row.get("split"),
            "authorship": row.get("authorship"),
            "authorship_rule": row.get("authorship_rule"),
            "title": row.get("title"),
            "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "tokens": len(sequence),
            "supervised_tokens": len(sequence) - 1,
            "input_ids": sequence,
        })
    too_long = [item for item in excluded if item.get("reason") == "exceeds 16384"]
    out = EXP / "config" / "train_sequences.jsonl"
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "status": "PASS" if rows and not too_long else "FAIL",
        "source": str(SOURCE),
        "source_sha256": sha256_file(SOURCE),
        "tokenizer": str(TOKENIZER),
        "boundary": {"bos": BOS, "end_of_text": END_OF_TEXT, "not_used": EOT},
        "documents": len(rows),
        "excluded": excluded,
        "authorship_counts_train_blogs": authorship,
        "tokens": sum(row["tokens"] for row in rows),
        "supervised_tokens": sum(row["supervised_tokens"] for row in rows),
        "max_tokens": max(row["tokens"] for row in rows),
        "min_tokens": min(row["tokens"] for row in rows),
        "limit": LIMIT,
        "over_limit": len(too_long),
        "dataset_sha256": sha256_file(out),
        "title_in_training_text": False,
        "documents_split": False,
        "packing": False,
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "dataset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("status", "documents", "tokens", "supervised_tokens", "max_tokens", "over_limit", "excluded")}, indent=2))


if __name__ == "__main__":
    main()
