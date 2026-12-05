"""Pair the new retrieval drafts with the existing no-retrieval drafts."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261122-005-content-reverse-sft/PAIRED_GENERATIONS.jsonl"
sys.path.insert(0, str(ROOT))
from eval_tools.bootstrap_ci import summarize_paired  # noqa: E402
from host_finetune.relabel_continuations import sentence_final  # noqa: E402
from host_finetune.voice_distance import PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance  # noqa: E402

spec = importlib.util.spec_from_file_location("score_suite", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
MAP = {"checkpoint_250": "checkpoint250", "content": "content", "title": "title"}


def main() -> None:
    new = [json.loads(line) for line in (EXP / "raw" / "generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = {row["id"] for row in new}
    old = []
    for line in PRIOR.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("source_id") in ids and row.get("arm") in MAP:
            old.append({
                "arm": MAP[row["arm"]],
                "id": row["source_id"],
                "title": row["title"],
                "output": row["answer"],
                "words": len(row["answer"].split()),
                "note_overlap": None,
                "adapter_sha256": row.get("adapter_sha256"),
            })
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    rows = old + new
    summary = {}
    for arm in ("checkpoint250", "checkpoint250_retrieval", "content", "content_retrieval", "title", "title_retrieval"):
        subset = [row for row in rows if row["arm"] == arm]
        summary[arm] = {
            "n": len(subset),
            "style": round(sum(style_distance(row["output"], style) for row in subset) / len(subset), 3),
            "perspective": round(sum(style_distance(row["output"], perspective) for row in subset) / len(subset), 3),
            "topic": round(sum(suite.topic_coverage(row["title"], row["output"]) or 0 for row in subset) / len(subset), 3),
            "completion": round(sum(1.0 if sentence_final(row["output"]) else 0.0 for row in subset) / len(subset), 3),
            "words": round(sum(row["words"] for row in subset) / len(subset), 1),
            "note_overlap": None if any(row.get("note_overlap") is None for row in subset) else round(sum(row["note_overlap"] for row in subset) / len(subset), 3),
        }
        print(arm, summary[arm], flush=True)
    by_key = {(row["arm"], row["id"]): row for row in rows}
    paired = {}
    for left, right in (("checkpoint250", "checkpoint250_retrieval"), ("content", "content_retrieval"), ("title", "title_retrieval")):
        diffs = [style_distance(by_key[(right, item)]["output"], style) - style_distance(by_key[(left, item)]["output"], style) for item in ids]
        paired[f"{right}_minus_{left}"] = summarize_paired(diffs, seed=298)
    report = {"means": summary, "paired_style": paired, "ids": sorted(ids), "label": "Panza-inspired blog retrieval. Not the email reproduction."}
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "scores.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
