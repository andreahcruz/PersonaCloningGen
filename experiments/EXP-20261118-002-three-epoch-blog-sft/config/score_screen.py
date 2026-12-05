"""Score the eight-prompt screen. Lower style and perspective are closer."""
from __future__ import annotations

import json
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import (  # noqa: E402
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    reference_profile,
    style_distance,
)

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    prompts = read_jsonl(EXP / "FROZEN_SCREEN_SAMPLE.jsonl")
    drafts = read_jsonl(EXP / "raw" / "screen_generations.jsonl")
    prompt_ids = {row["id"] for row in prompts}
    line_of = {row["id"]: row["source_line"] for row in read_jsonl(LEDGER) if row.get("source") == "blog"}
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    texts = {"dear_saastr": [], "conventional": []}
    for row in read_jsonl(LEDGER):
        if row.get("source") != "blog" or row.get("split") != "validation" or row["id"] in prompt_ids or not row.get("group_id"):
            continue
        title = row.get("title") or ""
        kind = "dear_saastr" if title.lower().startswith("dear saastr") else "conventional"
        texts[kind].append(cleaned[line_of[row["id"]]].get("content") or "")
    profiles = {
        kind: {
            "style": reference_profile(rows, STYLE_FEATURE_NAMES),
            "perspective": reference_profile(rows, PERSPECTIVE_FEATURE_NAMES),
        }
        for kind, rows in texts.items()
    }
    grouped: dict[str, list[dict]] = {}
    for draft in drafts:
        if draft["prompt_id"] not in {row["prompt_id"] for row in prompts}:
            continue
        answer = draft["answer"]
        stratum = draft["stratum"]
        grouped.setdefault(draft["arm"], []).append({
            "style": style_distance(answer, profiles[stratum]["style"]),
            "perspective": style_distance(answer, profiles[stratum]["perspective"]),
        })
    losses = {row["arm"]: row["validation_loss"] for row in read_jsonl(EXP / "metrics" / "validation_loss.jsonl")}
    arms = {}
    for arm, rows in grouped.items():
        style = sum(row["style"] for row in rows) / len(rows)
        perspective = sum(row["perspective"] for row in rows) / len(rows)
        step = int(arm.split("-")[-1]) if arm.startswith("step-") else 0
        arms[arm] = {
            "arm": arm,
            "step": step,
            "n": len(rows),
            "style": style,
            "perspective": perspective,
            "combined": (style + perspective) / 2,
            "validation_loss": losses.get(arm),
        }
    newest = max((row for row in arms.values() if str(row["arm"]).startswith("step-")), key=lambda row: row["step"])
    report = {"arms": arms, "latest": newest}
    (EXP / "metrics" / "screen_scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(newest), flush=True)


if __name__ == "__main__":
    main()
