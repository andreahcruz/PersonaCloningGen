"""Score stored drafts and apply the predefined screening rules. Does not generate."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CAMPAIGN, EXP
from host_finetune.voice_distance import style_distance

ROOT = Path(__file__).resolve().parents[3]
ending_spec = importlib.util.spec_from_file_location(
    "ending", ROOT / "experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py",
)
ending = importlib.util.module_from_spec(ending_spec)
ending_spec.loader.exec_module(ending)
suite_spec = importlib.util.spec_from_file_location(
    "blog_score_suite", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py",
)
suite = importlib.util.module_from_spec(suite_spec)
suite_spec.loader.exec_module(suite)

PROFILE_KEY = {
    "blog": "train_blog_excluding_panel",
    "x": "train_x",
    "linkedin": "train_linkedin",
}


def mean(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def load_profiles() -> dict:
    return json.loads((EXP / "metrics/reference_profiles.json").read_text(encoding="utf-8"))


def score_rows(rows: list[dict], profiles: dict) -> list[dict]:
    historical = profiles["october_blog_historical_evaluator"]
    scored = []
    for row in rows:
        if not row.get("answer"):
            continue
        medium = row.get("medium")
        bundle = profiles[PROFILE_KEY[medium]]
        answer = row["answer"]
        evidence = row.get("evidence_text") or ""
        from host_finetune.train_only_index import longest_shared_word_span
        shared = longest_shared_word_span(answer, evidence) if evidence else 0
        label = ending.classify(answer)
        scored.append({
            "phase": row.get("phase"),
            "key": row.get("key"),
            "medium": medium,
            "prompt_id": row.get("prompt_id"),
            "condition": row.get("condition"),
            "decode": row.get("decode"),
            "title": row.get("title"),
            "reused_from": row.get("reused_from"),
            "deviation": row.get("deviation"),
            "words": len(answer.split()),
            "prompt_tokens": row.get("prompt_tokens"),
            "generated_tokens": row.get("generated_tokens"),
            "stop_reason": row.get("stop_reason"),
            "seconds": row.get("seconds"),
            "ceiling": row.get("ceiling"),
            "temperature": row.get("temperature"),
            "top_p": row.get("top_p"),
            "repetition_penalty": row.get("repetition_penalty"),
            "dropped_blocks": "|".join(row.get("dropped_blocks") or []),
            "style_medium": style_distance(answer, bundle["style"]),
            "perspective_medium": style_distance(answer, bundle["perspective"]),
            "style_historical_blog": style_distance(answer, historical["style"]) if medium == "blog" else None,
            "perspective_historical_blog": style_distance(answer, historical["perspective"]) if medium == "blog" else None,
            "topic_coverage": suite.topic_coverage(row.get("title") or "", answer),
            "repetition": suite.repetition(answer),
            "ending_class": label,
            "high_confidence_incomplete": label in ending.HIGH_CONFIDENCE,
            "copied_8_words": shared >= 8,
            "longest_shared_words": shared,
        })
    return scored


def group_mean(rows: list[dict], key: str) -> dict[str, float | None]:
    grouped: dict[str, list] = {}
    for row in rows:
        grouped.setdefault(row[key], []).append(row)
    return {name: mean([row["style_medium"] for row in items]) for name, items in grouped.items()}


def smoke_decision(rows: list[dict]) -> dict:
    """Adopt a decoding change only when two mediums improve style by at least 0.05 without a repetition or incomplete regression."""
    smoke = [row for row in rows if row["phase"] == "smoke"]
    by_config: dict[str, list] = {}
    for row in smoke:
        by_config.setdefault(row["decode"], []).append(row)
    control = by_config.get("A") or []

    def cell(items: list[dict], medium: str) -> dict:
        chosen = [row for row in items if row["medium"] == medium]
        return {
            "style": mean([row["style_medium"] for row in chosen]),
            "topic": mean([row["topic_coverage"] for row in chosen]),
            "repetition": mean([row["repetition"] for row in chosen]),
            "incomplete": sum(bool(row["high_confidence_incomplete"]) for row in chosen),
            "n": len(chosen),
        }

    summary = {name: {medium: cell(items, medium) for medium in ("x", "linkedin", "blog")} for name, items in by_config.items()}
    winners = []
    if "A" not in summary:
        return {"rule": "Control A is not scored yet.", "summary": summary, "qualifying_configs": [], "adopted": "A", "reason": "No smoke rows."}
    for name, cells in summary.items():
        if name == "A":
            continue
        improved = 0
        blocked = False
        for medium in ("x", "linkedin", "blog"):
            base = summary["A"][medium]
            alt = cells[medium]
            if base["style"] is None or alt["style"] is None:
                blocked = True
                continue
            if alt["repetition"] is not None and base["repetition"] is not None and alt["repetition"] > base["repetition"] + 0.01:
                blocked = True
            if alt["incomplete"] > base["incomplete"]:
                blocked = True
            if alt["topic"] is not None and base["topic"] is not None and alt["topic"] < base["topic"] - 0.05:
                blocked = True
            if alt["style"] <= base["style"] - 0.05:
                improved += 1
        if not blocked and improved >= 2:
            winners.append(name)
    return {
        "rule": "Retain A unless a config improves medium style by at least 0.05 on two mediums, without raising repetition by more than 0.01, adding an incomplete ending, or dropping topic coverage by more than 0.05. One sample per cell cannot override this margin.",
        "summary": summary,
        "qualifying_configs": winners,
        "adopted": winners[0] if len(winners) == 1 else "A",
        "reason": "A single qualifying config was not identified." if len(winners) != 1 else f"Config {winners[0]} met the rule.",
    }


def select_h(rows: list[dict]) -> dict:
    """Per medium, keep components that help topic or style without a style regression above 0.05."""
    ablation = [row for row in rows if row["phase"] == "ablation"]
    by_medium = {}
    for medium in ("blog", "x", "linkedin"):
        items = [row for row in ablation if row["medium"] == medium]
        def metric(condition: str, field: str) -> float | None:
            return mean([row[field] for row in items if row["condition"] == condition])
        base_style = metric("A", "style_medium")
        base_topic = metric("A", "topic_coverage")
        base_rep = metric("A", "repetition") or 0
        details = {}
        eligible = []
        for condition in ("B", "C", "D", "E", "F", "G"):
            style = metric(condition, "style_medium")
            topic = metric(condition, "topic_coverage")
            rep = metric(condition, "repetition") or 0
            if style is None or base_style is None:
                continue
            style_delta = style - base_style
            topic_delta = None if topic is None or base_topic is None else topic - base_topic
            details[condition] = {
                "style": style, "style_delta": style_delta, "topic": topic, "topic_delta": topic_delta, "repetition": rep,
            }
            helpful = (topic_delta is not None and topic_delta >= 0.05) or style_delta <= -0.05
            safe = style_delta <= 0.05 and rep <= max(base_rep + 0.01, 0.02)
            if helpful and safe:
                eligible.append(condition)
        weak = False
        if not eligible and details:
            eligible = [min(details, key=lambda name: (details[name]["style_delta"], -(details[name]["topic_delta"] or 0)))]
            weak = True
        by_medium[medium] = {"components": eligible, "weak_fallback": weak, "details": details}
    return {
        "rule": "A component is complementary when topic coverage rises by 0.05 or style distance falls by 0.05, and style does not worsen by more than 0.05. Otherwise the least harmful component is a weak fallback. This is exploratory.",
        "by_medium": {medium: payload["components"] for medium, payload in by_medium.items()},
        "detail": by_medium,
    }


def write_csv(rows: list[dict]) -> None:
    destination = CAMPAIGN / "MULTIMEDIUM_ARCHITECTURE_ABLATION.csv"
    fields = [
        "phase", "medium", "prompt_id", "condition", "decode", "words", "prompt_tokens", "generated_tokens",
        "stop_reason", "seconds", "style_medium", "perspective_medium", "style_historical_blog",
        "topic_coverage", "repetition", "ending_class", "high_confidence_incomplete", "copied_8_words",
        "reused_from", "deviation", "dropped_blocks",
    ]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def prose_table(summary: dict) -> list[str]:
    lines = ["| Config | Medium | Style | Topic | Repetition | Incomplete |", "|---|---|---:|---:|---:|---:|"]
    for name in ("A", "B", "C", "D", "E", "F"):
        cells = summary.get(name) or {}
        for medium in ("x", "linkedin", "blog"):
            cell = cells.get(medium) or {}
            lines.append(
                f"| {name} | {medium} | {None if cell.get('style') is None else round(cell['style'], 3)} | "
                f"{None if cell.get('topic') is None else round(cell['topic'], 3)} | "
                f"{None if cell.get('repetition') is None else round(cell['repetition'], 4)} | {cell.get('incomplete')} |"
            )
    return lines


def main() -> None:
    rows = []
    path = EXP / "raw/runs.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    profiles = load_profiles()
    scored = score_rows(rows, profiles)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    write_csv(scored)
    decision = smoke_decision(scored)
    (EXP / "metrics/smoke_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    ablation_ready = all(
        any(row["phase"] == "ablation" and row["medium"] == medium and row["condition"] == "A" for row in scored)
        and any(row["phase"] == "ablation" and row["medium"] == medium and row["condition"] != "A" for row in scored)
        for medium in ("blog", "x", "linkedin")
    )
    selection = select_h(scored) if ablation_ready else {"by_medium": {}, "detail": {}, "rule": "Ablation is incomplete."}
    if ablation_ready:
        (EXP / "metrics/h_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    smoke_lines = [
        "# Decoding parameter smoke test",
        "",
        "Three development requests, one per medium: X on development:00, LinkedIn on development:04, and the Dear SaaStr blog on development:06. Social requests use the topic-conditioned instruction, which is an experimental deviation from the single historical placeholder prompt. The blog request uses the historical instruction.",
        "",
        decision["rule"],
        "",
        *prose_table(decision["summary"]),
        "",
        f"Qualifying configs: {decision['qualifying_configs'] or 'none'}. Adopted decoding: {decision['adopted']}. {decision['reason']}",
        "",
        "The earlier closeout comparison changed temperature to 0.5 and 0.9 and the repetition penalty to 1.05 and 1.00. Those runs are not this grid. They already showed that removing the repetition penalty caused loops, and a 0.9 temperature movement was smaller than seed noise. This smoke test does not replace that record.",
        "",
    ]
    (CAMPAIGN / "DECODING_PARAMETER_SMOKE_TEST.md").write_text("\n".join(smoke_lines), encoding="utf-8")
    print(json.dumps({"scored": len(scored), "adopted_decode": decision["adopted"], "h": selection["by_medium"]}, indent=2))


if __name__ == "__main__":
    main()
