"""Identities for the application-resolution run. Does not train."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PREV = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture"
ADAPTER = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
EXPECTED_ADAPTER = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
CHROMA_DIR = ROOT / "host_finetune/output/chroma_lemkin_train_only"
CHROMA_COLLECTION = "lemkin_train_only"
LIGHTRAG_SNAPSHOT = ROOT / "artifacts/lightrag/model_f/storage_expand_v1_snapshot"
LIGHTRAG_COPY = PREV / "raw/lightrag_query_copy"
PREV_RUNS = PREV / "raw/runs.jsonl"
PREV_RETRIEVAL = PREV / "raw/retrieval.json"
CAMPAIGN = ROOT / "research_campaign"
PERSONA_PATH = ROOT / "data/persona_profile.json"
EOS_IDS = [128001, 128008, 128009]
PAD_ID = 128009
RELIABLE_TOTAL = 4096
OLD_PANEL = ["development:00", "development:04", "development:06"]
NEW_IDS = ["development:01", "development:05", "development:08", "development:10", "development:13"]
DECODE = {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def load_development(ids: list[str]) -> dict[str, dict]:
    wanted = set(ids)
    found = {}
    with TOPICS.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stage") != "development" or row.get("prompt_id") not in wanted:
                continue
            found[row["prompt_id"]] = row
    missing = wanted - set(found)
    if missing:
        raise SystemExit(f"missing development topics: {sorted(missing)}")
    return found


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows
