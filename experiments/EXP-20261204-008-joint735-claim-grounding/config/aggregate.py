"""Summarize saved claim judgments. Does not call the judge."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261203-001-independent-architecture-eval/config"))

from host_finetune.voice_distance import style_distance  # noqa: E402
from write_assessments import topic_for  # noqa: E402

JUDGMENTS = EXP / "raw/claim_judgments.jsonl"
PROFILES = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json"
PROFILE_KEYS = {
    "blog": "train_blog_excluding_panel",
    "linkedin": "train_linkedin",
    "x": "train_x",
}
HYBRID_SCORES = ROOT / "experiments/EXP-20261204-006-joint735-hybrid-benchmark/metrics/per_generation.jsonl"
INDEPENDENT_GENERATIONS = ROOT / "experiments/EXP-20261203-001-independent-architecture-eval/raw/generations.jsonl"
TOPIC_CODES = ROOT / "experiments/EXP-20261203-001-independent-architecture-eval/metrics/topic_codes.json"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def mean(values: list[float | None]) -> float | None:
    kept = [value for value in values if value is not None]
    if not kept:
        return None
    return round(sum(kept) / len(kept), 4)


def rate(flags: list[bool | None]) -> float | None:
    kept = [flag for flag in flags if flag is not None]
    if not kept:
        return None
    return round(sum(1 for flag in kept if flag) / len(kept), 4)


def unsupported_claim_rate(counts: dict | None) -> float | None:
    if not counts:
        return None
    denominator = sum(counts.get(label, 0) for label in ("supported", "unsupported", "contradicted", "not_verifiable"))
    if denominator <= 0:
        return None
    return counts.get("unsupported", 0) / denominator


def cell_key(row: dict) -> tuple:
    return (row["panel"], row["medium"], row["architecture"], row["config_id"])


def attach_quality(rows: list[dict]) -> None:
    profiles = json.loads(PROFILES.read_text(encoding="utf-8"))
    codes = json.loads(TOPIC_CODES.read_text(encoding="utf-8"))
    drafts = {}
    for row in read_jsonl(INDEPENDENT_GENERATIONS):
        if row.get("adapter") == "dpo735":
            drafts[(row.get("arm"), row.get("key"))] = row.get("answer") or ""
    hybrid = {}
    for row in read_jsonl(HYBRID_SCORES):
        hybrid[row["key"]] = row
    for row in rows:
        if row["kind"] != "historical":
            continue
        source = row.get("source_row") or {}
        if row["panel"].startswith("independent-20261203-historical"):
            text = drafts.get((source.get("arm"), source.get("key")), "")
            profile = profiles[PROFILE_KEYS[row["medium"]]]
            if row.get("perspective_distance") is None and text:
                row["perspective_distance"] = style_distance(text, profile["perspective"])
                row["perspective_profile"] = PROFILE_KEYS[row["medium"]]
            row["style_profile"] = PROFILE_KEYS[row["medium"]]
            topic = topic_for({
                "adapter": "dpo735",
                "arm": source.get("arm"),
                "key": source.get("key"),
                "medium": row["medium"],
            }, codes)
            finished = row.get("finished")
            platform = row.get("platform_ok")
            row["semantic_joint"] = bool(finished) and bool(platform) and topic == "direct"
            row["semantic_joint_definition"] = "semantic_joint.v1 on the independent topic codes"
        elif row["panel"] == "independent-20261203-production-contract":
            scored = hybrid.get(source.get("key")) or {}
            row["style_distance"] = scored.get("style_distance_20261201", row.get("style_distance"))
            row["perspective_distance"] = scored.get("perspective_distance_20261201")
            row["finished"] = scored.get("finished", row.get("finished"))
            row["platform_ok"] = scored.get("platform_ok", row.get("platform_ok"))
            row["semantic_joint"] = scored.get("semantic_joint")
            row["style_profile"] = scored.get("style_profile_20261201")
            row["semantic_joint_definition"] = "semantic_joint.v1, production-contract reader"
        elif row["panel"].startswith("joint735-inference"):
            row["style_profile"] = "first 300 training posts"
            row["semantic_joint"] = None
            row["semantic_joint_definition"] = "not coded; the saved joint_success value is lexical_joint.v1"
        else:
            row["semantic_joint"] = None
            row["semantic_joint_definition"] = "not coded"


def summarize(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        if row["kind"] == "historical":
            grouped[cell_key(row)].append(row)
    summary = []
    for key, group in sorted(grouped.items()):
        applicable = [row for row in group if (row.get("rag") or {}).get("applicable")]
        rag_counts = [unsupported_claim_rate((row.get("rag") or {}).get("counts")) for row in applicable]
        summary.append({
            "panel": key[0],
            "medium": key[1],
            "architecture": key[2],
            "config_id": key[3],
            "sample_count": len(group),
            "grounding_n": len(applicable),
            "grounding_pass_rate": None if not applicable else rate([(row.get("rag") or {}).get("pass") for row in applicable]),
            "claim_support_rate": mean([(row.get("rag") or {}).get("claim_support_rate") for row in applicable]),
            "contradiction_rate": mean([(row.get("rag") or {}).get("contradiction_rate") for row in applicable]),
            "unsupported_claim_rate": mean(rag_counts),
            "style": mean([row.get("style_distance") for row in group]),
            "perspective": mean([row.get("perspective_distance") for row in group]),
            "completion": rate([row.get("finished") for row in group]),
            "semantic_joint": rate([row.get("semantic_joint") for row in group]),
            "style_profile": group[0].get("style_profile"),
            "semantic_joint_definition": group[0].get("semantic_joint_definition"),
            "unsupported_number_posts": rate([
                (row.get("numeric") or {}).get("quantities_outside_request_and_injected", 0) > 0
                for row in group
            ]),
            "judge_parsed": rate([row.get("parsed") for row in group]),
        })
    return summary


def same_reference(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        if row["kind"] in {"same_dense", "same_lightrag"}:
            grouped[(row["kind"],) + cell_key(row)].append(row)
    summary = []
    for key, group in sorted(grouped.items()):
        evidence = [row.get("evidence") or {} for row in group]
        summary.append({
            "reference": key[0],
            "panel": key[1],
            "medium": key[2],
            "architecture": key[3],
            "config_id": key[4],
            "sample_count": len(group),
            "evidence_support_rate": mean([item.get("claim_support_rate") for item in evidence]),
            "evidence_contradiction_rate": mean([item.get("contradiction_rate") for item in evidence]),
            "not_rag_grounding": True,
        })
    return summary


def pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def num(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.3f}"


def markdown(cells: list[dict]) -> str:
    lines = [
        "# Joint735 claim grounding",
        "",
        "Judge: `qwen2.5:14b`, temperature 0, blinded `claim_judge.claim_prompt`.",
        "Grounding pass uses `rag_grounding_report`: at least one verifiable claim, no contradiction, and claim support at least 0.5.",
        "Retrieval-off rows are excluded from that rate. Their RAG result stays not applicable.",
        "Style distances are not compared across the profile named on each panel.",
        "Unsupported-number posts are the October numeric diagnostic. They are not the grounding rate.",
        "",
    ]
    panels = []
    for cell in cells:
        if cell["panel"] not in panels:
            panels.append(cell["panel"])
    for panel in panels:
        chosen = [cell for cell in cells if cell["panel"] == panel]
        profile = chosen[0].get("style_profile") or "N/A"
        definition = chosen[0].get("semantic_joint_definition") or ""
        lines.append(f"## {panel}")
        lines.append("")
        lines.append(f"Style and perspective profile: {profile}. {definition}")
        lines.append("")
        lines.append("| Medium | Architecture | Sample count | Grounding pass rate | Claim support rate | Contradiction rate | Unsupported claim rate | Style | Perspective | Completion | Semantic joint | Unsupported-number posts |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cell in chosen:
            lines.append(
                "| {medium} | {architecture} | {sample_count} | {ground} | {support} | {contra} | {uns} | {style} | {persp} | {done} | {joint} | {numbers} |".format(
                    medium=cell["medium"],
                    architecture=cell["architecture"],
                    sample_count=cell["sample_count"],
                    ground="N/A" if cell["grounding_n"] == 0 else pct(cell["grounding_pass_rate"]),
                    support="N/A" if cell["grounding_n"] == 0 else pct(cell["claim_support_rate"]),
                    contra="N/A" if cell["grounding_n"] == 0 else pct(cell["contradiction_rate"]),
                    uns="N/A" if cell["grounding_n"] == 0 else pct(cell["unsupported_claim_rate"]),
                    style=num(cell["style"]),
                    persp=num(cell["perspective"]),
                    done=pct(cell["completion"]),
                    joint=pct(cell["semantic_joint"]),
                    numbers=pct(cell["unsupported_number_posts"]),
                )
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    rows = read_jsonl(JUDGMENTS)
    attach_quality(rows)
    cells = summarize(rows)
    paired = same_reference(rows)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/cells.json").write_text(json.dumps(cells, indent=2), encoding="utf-8")
    (EXP / "metrics/same_reference.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    (EXP / "metrics/comparison.md").write_text(markdown(cells), encoding="utf-8")
    print(json.dumps({"historical_cells": len(cells), "same_reference_cells": len(paired), "judgments": len(rows)}))


if __name__ == "__main__":
    main()
