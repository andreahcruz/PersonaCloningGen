"""Shared paths for the Joint735 Hybrid benchmark.

The historical arms stay in EXP-20261203-001. This package only reads them.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
HIST = ROOT / "experiments/EXP-20261203-001-independent-architecture-eval"
PRIOR = ROOT / "experiments/EXP-20261204-004-joint735-inference"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
ADAPTER = ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735"
EXPECTED_DIR_HASH = "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43"
EXPECTED_WEIGHT_HASH = "9eff5be2ab6ad84a0ae1a48bf853dd3ac210873a10a059ffe3cd30271d09af23"
BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
TOTAL_LIMIT = 4096
CAPS = {"blog": 2560, "linkedin": 768, "x": 256}
EOS = {128009, 128001}
BOS = 128000
FORBIDDEN_STOP = 128008
PROFILES_20261201 = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json"
PROFILE_KEYS = {
    "blog": "train_blog_excluding_panel",
    "x": "train_x",
    "linkedin": "train_linkedin",
}
ARM = "Joint735-Hybrid"
CONTRACT = "production-contract.v1"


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


def record_runtime(stage: str, seconds: float, **extra) -> None:
    path = EXP / "metrics/runtime.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    rows.append({"stage": stage, "seconds": round(seconds, 3), "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra})
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def benchmark_requests() -> list[dict]:
    manifest = json.loads((HIST / "INDEPENDENT_SAMPLE_MANIFEST.json").read_text(encoding="utf-8"))
    rows = []
    for item in manifest["requests"]:
        rows.append({
            "key": item["key"],
            "medium": item["medium"],
            "prompt": item["prompt"],
            "seed": item["seed"],
            "source_id": item.get("source_id"),
            "family_id": item.get("family_id"),
            "title": item.get("title"),
            "topic": item.get("topic"),
            "panel": "independent-20261203",
            "arm": ARM,
        })
    rows.sort(key=lambda row: ({"x": 0, "linkedin": 1, "blog": 2}[row["medium"]], row["seed"]))
    return rows


NORTHWIND_FACTS = [
    {"id": "arr", "low": "Northwind Analytics is at $4 million ARR.", "high": "Northwind Analytics is at $40 million ARR."},
    {"id": "growth", "low": "Northwind Analytics is growing 15% a year.", "high": "Northwind Analytics is growing 65% a year."},
    {"id": "team", "low": "Northwind Analytics has a sales team of 3.", "high": "Northwind Analytics has a sales team of 30."},
]
INSTRUCTION = {
    "blog": "Write a blog post in the style of Jason Lemkin about: {topic}",
    "linkedin": "Write a LinkedIn post in the style of Jason Lemkin about: {topic}",
    "x": "Write an X post in the style of Jason Lemkin about: {topic}",
}


def northwind_requests() -> list[dict]:
    """The existing 18 planted-fact requests. Seeds are assigned before generation.

    This does not open or rewrite the EXP-004 counterfactual files.
    """
    rows = []
    index = 0
    for fact in NORTHWIND_FACTS:
        for level in ("low", "high"):
            sentence = fact[level]
            topic = f"what Northwind Analytics should change next. Use only this supplied fact: {sentence}"
            for medium in ("blog", "linkedin", "x"):
                rows.append({
                    "key": f"cf-{fact['id']}-{level}-{medium}",
                    "medium": medium,
                    "prompt": INSTRUCTION[medium].format(topic=topic),
                    "seed": 2987901 + index,
                    "source_id": None,
                    "family_id": None,
                    "title": None,
                    "topic": topic,
                    "panel": "northwind-18",
                    "arm": ARM,
                    "fact_id": fact["id"],
                    "level": level,
                    "supplied": sentence,
                })
                index += 1
    return rows


def build_messages(item: dict, slot: dict | None) -> tuple[list[dict], dict]:
    import sys

    sys.path.insert(0, str(ROOT / "experiments/EXP-20261203-002-medium-alignment/config"))
    from render_context import render

    medium = item["medium"]
    contract = {"medium": medium}
    if medium == "x":
        contract["character_limit"] = 280
    elif medium == "linkedin":
        contract["character_limit"] = 3000
    slot = slot or {}
    style = slot.get("style") if medium == "blog" else None
    evidence = (slot.get("dense") or {}).get("hits") or [] if medium == "blog" else []
    payload = {
        "schema": "generator-context.v1",
        "request": item["prompt"],
        "medium_contract": contract,
        "persona_guidance": "",
        "style_examples": [style] if style else [],
        "factual_evidence": evidence if medium == "blog" else [],
    }
    messages = render(payload)
    system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
    sections = {
        "system": system,
        "style": (style or {}).get("text") or "",
        "evidence": "\n".join(hit.get("text") or "" for hit in evidence),
        "user": item["prompt"],
    }
    return messages, sections
