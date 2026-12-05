"""Label the substantive admitted-train social pool. Resumable. No prompt search.

Reuses the 205 EXP-20261116-002 candidates. Leaves known-invalid and previously
rejected rows in those tiers. New posts get one social-label-v4 topic and at
most one repair from the existing EXP-20261115-007 checker.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EXP4 = ROOT / "experiments/EXP-20261115-004-social-label-readiness/config"
EXP7 = ROOT / "experiments/EXP-20261115-007-automated-topic-repair/config"
sys.path.insert(0, str(EXP4))
sys.path.insert(0, str(EXP7))

import label_social_v4 as generator  # noqa: E402
import pipeline  # noqa: E402
from pipeline import inspect, repair_topic  # noqa: E402

# 32B does not fit this 16 GB GPU without layer offload. The labeler's own
# fallback is 14B. LABEL_MODEL selects it for the rows still to be written.
LABEL_MODEL = os.environ.get("LABEL_MODEL", generator.PRIMARY_MODEL)
generator.PRIMARY_MODEL = LABEL_MODEL
pipeline.GENERATOR_MODEL = LABEL_MODEL

ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
CLASSES = ROOT / "experiments/EXP-20261115-004-social-label-readiness/raw/train_social_classes.jsonl"
CANDIDATES = ROOT / "experiments/EXP-20261116-002-mixed-format-style/config/label_candidates.jsonl"
TIERS = ROOT / "experiments/EXP-20261116-002-mixed-format-style/config/label_tiers.jsonl"
JOURNAL = EXP / "raw" / "label_journal.jsonl"
CENSUS = EXP / "metrics" / "pool_reconciliation.json"

POOL = {
    ("linkedin", "original_argument"),
    ("linkedin", "personal_anecdote"),
    ("x", "original_argument"),
    ("x", "authentic_question"),
    ("x", "personal_anecdote"),
}
REUSE = {"audited_suitable", "auto_accept_original", "auto_accept_unaudited_rewrite"}
SESSION_ROUNDUPS = {"blog:2126", "blog:2998", "blog:2409", "blog:3055", "blog:3356"}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_pool() -> tuple[list[dict], dict]:
    classes = {row["id"]: row for row in read_jsonl(CLASSES)}
    admitted = {}
    families = {}
    for row in read_jsonl(ADMITTED):
        families.setdefault(row["group_id"], set()).add(row["split"])
        if row.get("split") == "train":
            admitted[row["id"]] = row
    pool = []
    for source_id, cls in classes.items():
        key = (cls.get("source"), cls.get("content_class"))
        if key not in POOL or cls.get("split") != "train":
            continue
        body = admitted.get(source_id)
        if body is None:
            continue
        other = families[body["group_id"]] - {"train"}
        pool.append({
            "source_document_id": source_id,
            "source": body["source"],
            "group_id": body["group_id"],
            "content_class": cls["content_class"],
            "style_eligible": cls["style_eligible"],
            "topic_eligible": cls["topic_eligible"],
            "reject_reason": cls.get("reject_reason"),
            "class_reasons": cls.get("class_reasons"),
            "classifier_version": cls.get("classifier_version"),
            "body": body["body"],
            "body_sha256": body["body_sha256"],
            "cross_split_family": sorted(other),
        })
    return pool, families


def load_inventory() -> tuple[dict, dict]:
    candidates = {row["source_document_id"]: row for row in read_jsonl(CANDIDATES)}
    tiers = {row["source_document_id"]: row for row in read_jsonl(TIERS)}
    return candidates, tiers


def instruction_for(source: str, topic: str) -> str:
    name = {"linkedin": "LinkedIn post", "x": "X post", "blog": "blog post"}[source]
    return f"Write a {name} in the style of Jason Lemkin about: {topic}"


def content_dict(row: dict) -> dict:
    return {
        "content_class": row["content_class"],
        "style_eligible": row["style_eligible"],
        "topic_eligible": row["topic_eligible"],
        "reject_reason": row.get("reject_reason"),
    }


def one_pass(post: str, content: dict) -> dict:
    """One generation, one verification, and at most one semantic correction."""
    generated = generator.ollama(generator.PRIMARY_MODEL, post)
    parsed = generated["parsed"]
    gated = generator.apply_label(post, content, parsed)
    raw_topic = parsed.get("topic") if isinstance(parsed, dict) else None
    if not isinstance(raw_topic, str):
        raw_topic = ""
    raw_topic = raw_topic.strip().rstrip(".")
    record = {
        "generator_model": generated["model"],
        "generator_prompt_version": generator.PROMPT_VERSION,
        "generator_prompt_sha256": generator.prompt_sha(),
        "raw_generation": parsed,
        "repair_count": 0,
        "human_approved": False,
    }
    if not raw_topic:
        record.update(decision="uncertain", topic=None, reason=gated.get("abstain_rule") or "model_abstain")
        return record
    checked = inspect(post, gated.get("topic") or raw_topic, content)
    record["first_check"] = {key: checked[key] for key in ("route", "stage_reasons", "verifier_decision", "verifier_reasons", "verifier_note", "model")}
    if checked["route"] == "accept" and gated.get("topic_accept"):
        record.update(decision="accepted_original", topic=gated["topic"], reason=None)
        return record
    if checked["route"] == "reject":
        record.update(decision="rejected", topic=None, reason=",".join(checked["stage_reasons"]))
        return record
    revised = repair_topic(post, gated.get("topic") or raw_topic, checked["stage_reasons"], checked["verifier_note"])
    record["repair_count"] = 1
    record["repair_model"] = revised["model"]
    record["repair_raw_topic"] = revised["topic"]
    repaired = generator.apply_label(post, content, {"topic": revised["topic"], "abstain": revised["abstain"]})
    if not repaired.get("topic_accept"):
        record.update(decision="uncertain", topic=None, reason=repaired.get("abstain_rule") or "repair_not_usable")
        return record
    second = inspect(post, repaired["topic"], content)
    record["second_check"] = {key: second[key] for key in ("route", "stage_reasons", "verifier_decision", "verifier_reasons", "verifier_note", "model")}
    if second["route"] == "accept":
        record.update(decision="accepted_after_one_correction", topic=repaired["topic"], reason=None)
        return record
    if second["route"] == "reject":
        record.update(decision="rejected", topic=None, reason=",".join(second["stage_reasons"]))
        return record
    record.update(decision="uncertain", topic=None, reason=",".join(second["stage_reasons"]) or "still_uncertain")
    return record


def main() -> None:
    pool, _families = load_pool()
    candidates, tiers = load_inventory()
    pool_ids = {row["source_document_id"] for row in pool}
    outside = [source_id for source_id in candidates if source_id not in pool_ids]
    by_class = Counter((row["source"], row["content_class"]) for row in pool)
    cross = [row["source_document_id"] for row in pool if row["cross_split_family"]]
    census = {
        "pool_definition": "LinkedIn original_argument and personal_anecdote; X original_argument, authentic_question, and personal_anecdote. Admitted train only. Short observations stay out.",
        "pool_documents": len(pool),
        "by_source_class": {f"{source}:{name}": count for (source, name), count in sorted(by_class.items())},
        "candidate_overlap": sum(1 for row in pool if row["source_document_id"] in candidates),
        "candidates_outside_pool": len(outside),
        "cross_split_family_documents": len(cross),
        "session_roundups_excluded_from_blogs": sorted(SESSION_ROUNDUPS),
    }
    EXP.joinpath("metrics").mkdir(parents=True, exist_ok=True)
    CENSUS.write_text(json.dumps(census, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(census), flush=True)
    if "--census-only" in sys.argv:
        return

    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if JOURNAL.is_file():
        for row in read_jsonl(JOURNAL):
            done[row["source_document_id"]] = row
    with JOURNAL.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(pool, 1):
            source_id = row["source_document_id"]
            if source_id in done:
                continue
            tier_row = tiers.get(source_id)
            tier = tier_row["tier"] if tier_row else None
            candidate = candidates.get(source_id)
            if candidate and tier in REUSE:
                outcome = {
                    "decision": "reused_candidate",
                    "topic": candidate["topic"],
                    "tier": tier,
                    "disclosed_noise": bool(candidate["disclosed_noise"]),
                    "human_approved": False,
                    "repair_count": 0,
                    "provenance": "EXP-20261116-002 label inventory",
                }
            elif tier == "known_invalid":
                outcome = {
                    "decision": "known_invalid",
                    "topic": None,
                    "tier": tier,
                    "human_approved": False,
                    "reason": "existing inventory",
                    "provenance": "EXP-20261116-002 label inventory",
                }
            elif tier == "rejected_or_uncertain":
                outcome = {
                    "decision": "prior_uncertain_or_rejected",
                    "topic": None,
                    "tier": tier,
                    "human_approved": False,
                    "reason": "existing inventory",
                    "provenance": "EXP-20261116-002 label inventory",
                }
            else:
                started = time.perf_counter()
                outcome = one_pass(row["body"], content_dict(row))
                outcome["elapsed_seconds"] = round(time.perf_counter() - started, 3)
                outcome["provenance"] = "social-label-v4 plus one EXP-20261115-007 repair"
                outcome["tier"] = None
                outcome["disclosed_noise"] = outcome["decision"].startswith("accepted")
            if outcome.get("topic"):
                outcome["instruction"] = instruction_for(row["source"], outcome["topic"])
            public = {
                "source_document_id": source_id,
                "source": row["source"],
                "group_id": row["group_id"],
                "content_class": row["content_class"],
                "classifier_version": row["classifier_version"],
                "body_sha256": row["body_sha256"],
                "cross_split_family": row["cross_split_family"],
                **outcome,
            }
            handle.write(json.dumps(public, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{index}/{len(pool)} {source_id} {outcome['decision']}", flush=True)


if __name__ == "__main__":
    main()
