"""Score frozen generations with the October evaluator and the frozen diagnostic."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP / "config"))

from eval_tools.bootstrap_ci import summarize_paired  # noqa: E402
from eval_tools.voice_fixed import fixed_length_distance  # noqa: E402
from host_finetune.voice_distance import (  # noqa: E402
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    reference_profile,
    style_distance,
)
from prepare import (  # noqa: E402
    CLEAN,
    LEDGER,
    TRAIN_BLOG,
    EXEC,
    score_draft,
    read_jsonl,
)

FILES = {"blog": CLEAN}


def load_cleaned() -> dict[int, dict]:
    rows = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if line.strip():
                rows[index] = json.loads(line)
    return rows


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "screen"
    topics = read_jsonl(EXP / ("FROZEN_SCREENING_TOPICS.jsonl" if stage == "screen" else "FROZEN_CONFIRMATION_TOPICS.jsonl"))
    all_topics = read_jsonl(EXP / "FROZEN_SCREENING_TOPICS.jsonl") + read_jsonl(EXP / "FROZEN_CONFIRMATION_TOPICS.jsonl")
    evidence = {row["prompt_id"]: row for row in read_jsonl(EXP / "FROZEN_RETRIEVAL_EVIDENCE.jsonl")}
    style_path = EXP / "FROZEN_STYLE_EXEMPLARS.json"
    exemplars = json.loads(style_path.read_text(encoding="utf-8")) if style_path.is_file() else []
    drafts = [row for row in read_jsonl(EXP / "raw" / "generations.jsonl") if row.get("stage") == stage]
    ledger = read_jsonl(LEDGER)
    cleaned = load_cleaned()
    held = {row["id"] for row in all_topics}
    train_groups = set()
    for row in read_jsonl(EXEC)[:4000]:
        if row.get("group_id"):
            train_groups.add(row["group_id"])
    for row in read_jsonl(TRAIN_BLOG):
        if row.get("group_id"):
            train_groups.add(row["group_id"])
    line_of = {row["id"]: row for row in ledger if row.get("source") == "blog"}
    grouped = {"dear_saastr": [], "conventional": []}
    for row in ledger:
        if row.get("source") != "blog" or row.get("split") != "validation" or row.get("disposition") != "admitted":
            continue
        if row["id"] in held or row.get("group_id") in train_groups or not row.get("source_line"):
            continue
        article = cleaned[int(row["source_line"])]
        title = article.get("title") or ""
        kind = "dear_saastr" if title.lower().startswith("dear saastr") else "conventional"
        grouped[kind].append(article.get("content") or "")
    profiles = {
        key: {
            "style": reference_profile(texts, STYLE_FEATURE_NAMES),
            "perspective": reference_profile(texts, PERSPECTIVE_FEATURE_NAMES),
            "n": len(texts),
        }
        for key, texts in grouped.items()
        if texts
    }
    scored = []
    for draft in drafts:
        ev = evidence.get(draft["prompt_id"], {})
        if draft["condition"] == "off":
            ev_text = ""
        elif draft["condition"] == "style":
            ev_text = "\n".join(item["text"] for item in exemplars)
        else:
            ev_text = "\n".join(hit["text"] for hit in ev.get("hits") or [])
        source = cleaned[int(line_of[draft["source_id"]]["source_line"])].get("content") or ""
        diagnostic = score_draft(draft["answer"], draft["title"], ev_text, source)
        profile = profiles[draft["stratum"]]
        fixed, _ = fixed_length_distance(draft["answer"], 200, lambda text: style_distance(text, profile["style"]))
        scored.append({
            "arm": draft["arm"],
            "condition": draft["condition"],
            "prompt_id": draft["prompt_id"],
            "stratum": draft["stratum"],
            "stop_reason": draft.get("stop_reason"),
            "tokens": draft.get("generated_tokens_including_stop"),
            "seconds": draft.get("seconds"),
            "full_style": style_distance(draft["answer"], profile["style"]),
            "fixed_200_style": fixed,
            "perspective": style_distance(draft["answer"], profile["perspective"]),
            **diagnostic,
        })
    out = EXP / "metrics" / f"{stage}_scored.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    groups = defaultdict(list)
    for row in scored:
        groups[(row["arm"], row["condition"])].append(row)
    summary = {}
    for key, rows in sorted(groups.items()):
        def avg(name, rows=rows):
            values = [row[name] for row in rows if row.get(name) is not None]
            return round(sum(values) / len(values), 4) if values else None
        summary[f"{key[0]}|{key[1]}"] = {
            "n": len(rows),
            "full_style": avg("full_style"),
            "fixed_200_style": avg("fixed_200_style"),
            "perspective": avg("perspective"),
            "unsupported_urls": avg("unsupported_urls"),
            "url_draft_rate": round(sum(row["unsupported_urls"] > 0 for row in rows) / len(rows), 4),
            "unsupported_money": avg("unsupported_money"),
            "unsupported_numbers": avg("unsupported_numbers"),
            "unsupported_name_spans": avg("unsupported_name_spans"),
            "event_candidates": avg("first_person_event_candidates"),
            "copied_evidence_12grams": avg("copied_evidence_12grams"),
            "copied_source_12grams": avg("copied_source_12grams"),
            "words": avg("words"),
            "sentence_final": avg("sentence_final"),
            "eos_rate": round(sum(row["stop_reason"] == "eos" for row in rows) / len(rows), 4),
        }
    paired = []
    by = {(row["arm"], row["condition"], row["prompt_id"]): row for row in scored}
    arms = sorted({row["arm"] for row in scored if row["arm"] != "checkpoint_250"})
    for arm in arms:
        for condition in sorted({row["condition"] for row in scored}):
            deltas = []
            for topic in topics:
                left = by.get(("checkpoint_250", condition, topic["prompt_id"]))
                right = by.get((arm, condition, topic["prompt_id"]))
                if left and right:
                    deltas.append(right["full_style"] - left["full_style"])
            if deltas:
                paired.append({
                    "arm": arm,
                    "condition": condition,
                    "metric": "full_style_minus_checkpoint_250",
                    "n": len(deltas),
                    **summarize_paired(deltas, seed=298),
                })
    (EXP / "metrics" / f"{stage}_summary.json").write_text(
        json.dumps({"profiles": {key: value["n"] for key, value in profiles.items()}, "means": summary, "paired_style": paired}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
