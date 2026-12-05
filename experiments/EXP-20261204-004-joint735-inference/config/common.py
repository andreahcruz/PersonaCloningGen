"""Shared paths and the Joint735 prompt contract.

The matrix cells differ only by the four context toggles. The user
instruction and the generator-context.v1 renderer stay fixed.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
ADAPTER = ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735"
EXPECTED_DIR_HASH = "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43"
EXPECTED_WEIGHT_HASH = "9eff5be2ab6ad84a0ae1a48bf853dd3ac210873a10a059ffe3cd30271d09af23"
BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
SEED = 298735
TOTAL_LIMIT = 4096
EVIDENCE_WORD_BUDGET = 240
STYLE_WORDS = 70
DENSE_CHUNK_WORDS = 120
EOS_IDS = [128001, 128008, 128009]
PAD_ID = 128009
INSTRUCTIONS = {
    "blog": "Write a blog post in the style of Jason Lemkin about: {topic}",
    "x": "Write an X post in the style of Jason Lemkin about: {topic}",
    "linkedin": "Write a LinkedIn post in the style of Jason Lemkin about: {topic}",
}
PROVISIONAL_CAPS = {"blog": 2560, "linkedin": 768, "x": 256}


def matrix() -> list[dict]:
    return json.loads((EXP / "config/matrix.json").read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def record_runtime(stage: str, seconds: float, **extra) -> None:
    path = EXP / "metrics/runtime.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    rows.append({"stage": stage, "seconds": round(seconds, 3), "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra})
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def render_messages(row: dict, config: dict, profile: str, evidence: list[dict], graph: list[dict], style: dict | None) -> tuple[list[dict], dict]:
    """Return chat messages and the section texts used for copy attribution."""
    import sys

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "experiments/EXP-20261203-002-medium-alignment/config"))
    from host_finetune.medium_guidance import PLATFORM_CHAR_LIMITS, _FORMAT
    from render_context import render

    contract = {"medium": row["medium"]}
    limit = PLATFORM_CHAR_LIMITS.get(row["medium"])
    if limit:
        contract["character_limit"] = limit
    payload = {
        "schema": "generator-context.v1",
        "request": row["request"],
        "medium_contract": contract,
        "persona_guidance": profile if config["profile"] else "",
        "style_examples": [style] if config["style"] and style else [],
        "factual_evidence": evidence if config["retrieval"] == "dense" else [],
        "graph_propositions": graph if config["retrieval"] == "lightrag" else [],
    }
    messages = render(payload)
    format_text = ""
    if config["format"]:
        format_text = "Format instructions\n" + _FORMAT[row["medium"]]
        if messages and messages[0]["role"] == "system":
            messages[0] = dict(messages[0])
            messages[0]["content"] = messages[0]["content"] + "\n\n" + format_text
        else:
            messages.insert(0, {"role": "system", "content": format_text})
    system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
    sections = {
        "system": system,
        "profile": profile if config["profile"] else "",
        "style": (style or {}).get("text", "") if config["style"] else "",
        "evidence": "\n".join(item.get("text") or "" for item in (evidence if config["retrieval"] == "dense" else graph if config["retrieval"] == "lightrag" else [])),
        "format": format_text,
        "user": row["request"],
    }
    return messages, sections
