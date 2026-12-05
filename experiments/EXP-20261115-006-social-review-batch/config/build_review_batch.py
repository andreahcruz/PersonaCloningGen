"""Assemble a 250-row human-review batch. Does not edit prompts or prior experiments."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
EXP5 = ROOT / "experiments/EXP-20261115-005-topic-verification/config"
EXP4 = ROOT / "experiments/EXP-20261115-004-social-label-readiness/config"
sys.path.insert(0, str(EXP4))
sys.path.insert(0, str(EXP5))

import label_social_v4 as generator  # noqa: E402
from classify_content import classify  # noqa: E402
from verify_topic import PRIMARY_MODEL, normalize, ollama as verify, prompt_sha  # noqa: E402

ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
DISPOSITIONS = ROOT / "experiments/EXP-20261003-003-complete-source-sft-v3/raw/dispositions.jsonl"
REUSED = ROOT / "experiments/EXP-20261115-005-topic-verification/raw/fresh_verified_packets.jsonl"
CLEAN = {
    "linkedin": ROOT / "data/cleaned/jasonlemkinlinkedin.jsonl",
    "x": ROOT / "data/cleaned/jasonlk_originals.jsonl",
}
TARGETS = {"linkedin": 150, "x": 100}
CLASSES = {
    "linkedin": {"original_argument", "personal_anecdote", "short_observation"},
    "x": {"original_argument", "short_observation", "authentic_question", "personal_anecdote"},
}
DRAW = {"linkedin": 130, "x": 120}
SEED = 601
SPACE = re.compile(r"\s+")


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def norm_body(text: str) -> str:
    return SPACE.sub(" ", (text or "").lower()).strip()


def jaccard(left: str, right: str) -> float:
    a = set(left.split())
    b = set(right.split())
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def metadata() -> dict:
    found = {}
    for medium, path in CLEAN.items():
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                found[(medium, line_no)] = {
                    "author": row.get("author"),
                    "author_source": row.get("author_source"),
                    "username": row.get("username"),
                    "created_at": row.get("created_at") or row.get("published_text"),
                    "source_url": row.get("url"),
                    "title": row.get("title") or "",
                    "is_reply": bool(row.get("is_reply")),
                    "is_repost_or_quote": bool(row.get("is_repost_or_quote")),
                }
    return found


def blocked_groups(admitted: list[dict]) -> set[str]:
    blocked = {row["group_id"] for row in admitted if row.get("split") != "train"}
    keys = set()
    if DISPOSITIONS.exists():
        for row in read_jsonl(DISPOSITIONS):
            if "gold_overlap_family" in (row.get("reasons") or []):
                keys.add((row.get("source_file"), int(row.get("source_line") or 0)))
                for group in row.get("prior_group_ids") or []:
                    blocked.add(group)
    for row in admitted:
        if (row.get("source_file"), int(row.get("source_line") or 0)) in keys:
            blocked.add(row["group_id"])
    return blocked


def candidate_from(row: dict, meta: dict, origin: str) -> dict:
    info = meta.get((row["source"], int(row["source_line"])), {})
    topic = row.get("topic") or ""
    return {
        "review_id": None,
        "source_document_id": row.get("source_document_id") or row["id"],
        "group_id": row["group_id"],
        "split": row["split"],
        "platform": row["source"],
        "content_class": row["content_class"],
        "style_eligible": bool(row.get("style_eligible")),
        "topic_eligible": bool(row.get("topic_eligible")),
        "style_suitable": None,
        "topic_suitable": None,
        "final_human_verification": None,
        "rejection_reason": None,
        "topic": topic,
        "topic_words": len(topic.split()),
        "verifier_decision": row.get("verifier_decision"),
        "verifier_reasons": row.get("verifier_reasons") or [],
        "verifier_note": row.get("verifier_note") or "",
        "words": row.get("words") or len(row["body"].split()),
        "supervised_tokens": row.get("supervised_tokens"),
        "body": row["body"],
        "authorship": row.get("authorship"),
        "source_file": row.get("source_file"),
        "source_line": row.get("source_line"),
        "source_sha256": row.get("source_sha256") or row.get("body_sha256"),
        "origin": origin,
        "generator_prompt_version": row.get("generator_prompt_version") or generator.PROMPT_VERSION,
        "generator_prompt_sha256": row.get("generator_prompt_sha256") or generator.prompt_sha(),
        "verifier_version": row.get("verifier_version"),
        "verifier_prompt_sha256": row.get("verifier_prompt_sha256") or prompt_sha(),
        "human_decision": None,
        "human_explanation": None,
        **info,
    }


def too_close(body: str, kept_norms: list[str]) -> bool:
    current = norm_body(body)
    for prior in kept_norms:
        if current == prior or jaccard(current, prior) >= 0.8:
            return True
    return False


def assign_ids(rows: list[dict]) -> list[dict]:
    counts = {"linkedin": 0, "x": 0}
    ordered = []
    for platform in ("linkedin", "x"):
        for row in rows:
            if row["platform"] != platform:
                continue
            counts[platform] += 1
            row["review_id"] = f"review-{platform}-{counts[platform]:03d}"
            ordered.append(row)
    return ordered


def main() -> None:
    admitted = [json.loads(line) for line in ADMITTED.open(encoding="utf-8") if line.strip()]
    by_id = {row["id"]: row for row in admitted}
    held = blocked_groups(admitted)
    meta = metadata()
    kept = []
    used_ids = set()
    used_groups = set()
    norms = []
    reused_available = 0
    for row in read_jsonl(REUSED):
        if row.get("verifier_decision") != "ACCEPT":
            continue
        platform = row["source"]
        if row.get("content_class") not in CLASSES[platform]:
            continue
        if row.get("split") != "train" or row["group_id"] in held:
            continue
        reused_available += 1
        if len([item for item in kept if item["platform"] == platform]) >= TARGETS[platform]:
            continue
        if row["source_document_id"] in used_ids or row["group_id"] in used_groups:
            continue
        if too_close(row["body"], norms):
            continue
        source = by_id[row["source_document_id"]]
        item = candidate_from({**row, "supervised_tokens": source.get("supervised_tokens"), "source_file": source.get("source_file")}, meta, "reused-exp-005")
        kept.append(item)
        used_ids.add(item["source_document_id"])
        used_groups.add(item["group_id"])
        norms.append(norm_body(item["body"]))
    reused_counts = {platform: sum(item["platform"] == platform and item["origin"] == "reused-exp-005" for item in kept) for platform in TARGETS}
    print("reused", reused_counts, "available_before_dedupe", reused_available, flush=True)

    public = OUT / "review_candidates.jsonl"
    public.parent.mkdir(parents=True, exist_ok=True)
    if public.exists():
        for row in read_jsonl(public):
            if row["source_document_id"] not in used_ids:
                kept.append(row)
                used_ids.add(row["source_document_id"])
                used_groups.add(row["group_id"])
                norms.append(norm_body(row["body"]))

    rng = random.Random(SEED)
    pools = {platform: [] for platform in TARGETS}
    for row in admitted:
        platform = row.get("source")
        if platform not in TARGETS or row.get("split") != "train":
            continue
        if row["id"] in used_ids or row["group_id"] in used_groups or row["group_id"] in held:
            continue
        content = classify(row["body"], row)
        if content["content_class"] not in CLASSES[platform] or not content["topic_eligible"]:
            continue
        pools[platform].append((row, content))
    for platform, pool in pools.items():
        rng.shuffle(pool)
        pools[platform] = pool[: DRAW[platform]]
    manifest = OUT / "raw" / "generation_manifest.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        with manifest.open("w", encoding="utf-8") as handle:
            for platform, pool in pools.items():
                for row, content in pool:
                    handle.write(json.dumps({"id": row["id"], "platform": platform, "content_class": content["content_class"], "seed": SEED}) + "\n")
    queue = []
    for line in manifest.open(encoding="utf-8"):
        item = json.loads(line)
        row = by_id[item["id"]]
        content = classify(row["body"], row)
        queue.append((row, content))

    def filled() -> bool:
        return all(sum(item["platform"] == platform for item in kept) >= TARGETS[platform] for platform in TARGETS)

    with public.open("a", encoding="utf-8") as handle:
        for row, content in queue:
            if filled():
                break
            if sum(item["platform"] == row["source"] for item in kept) >= TARGETS[row["source"]]:
                continue
            if row["id"] in used_ids or row["group_id"] in used_groups or too_close(row["body"], norms):
                continue
            generated = generator.ollama(PRIMARY_MODEL, row["body"])
            label = generator.apply_label(row["body"], content, generated["parsed"])
            decision = None
            reasons = []
            note = ""
            verifier_version = None
            if label.get("topic_accept"):
                checked = verify(row["body"], label["topic"])
                verdict = normalize(checked["parsed"])
                decision = verdict["verifier_decision"]
                reasons = verdict["verifier_reasons"]
                note = verdict["verifier_note"]
                verifier_version = verdict["verifier_version"]
            print(row["id"], label.get("topic") or label.get("abstain_rule"), decision, flush=True)
            if decision != "ACCEPT":
                continue
            packed = {
                **row,
                **content,
                **label,
                "source_document_id": row["id"],
                "words": len(row["body"].split()),
                "verifier_decision": decision,
                "verifier_reasons": reasons,
                "verifier_note": note,
                "verifier_version": verifier_version,
                "generator_prompt_version": generator.PROMPT_VERSION,
                "generator_prompt_sha256": generator.prompt_sha(),
                "verifier_prompt_sha256": prompt_sha(),
            }
            item = candidate_from(packed, meta, "generated-for-review")
            kept.append(item)
            used_ids.add(item["source_document_id"])
            used_groups.add(item["group_id"])
            norms.append(norm_body(item["body"]))
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            handle.flush()

    final = assign_ids(kept)
    # Rewrite the public file in review order, including reused rows that were only in memory.
    with public.open("w", encoding="utf-8") as handle:
        for row in final:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / "review_candidates.json").write_text(json.dumps(final, ensure_ascii=False), encoding="utf-8")
    summary = {
        "reused_available_before_dedupe": reused_available,
        "reused_kept": reused_counts,
        "generated": {platform: sum(row["origin"] == "generated-for-review" and row["platform"] == platform for row in final) for platform in TARGETS},
        "final_counts": {platform: sum(row["platform"] == platform for row in final) for platform in TARGETS},
        "groups": len({row["group_id"] for row in final}),
        "held_family_overlap": sum(row["group_id"] in held for row in final),
        "non_train": sum(row["split"] != "train" for row in final),
    }
    (OUT / "metrics").mkdir(exist_ok=True)
    (OUT / "metrics" / "batch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    digest = hashlib.sha256(public.read_bytes()).hexdigest()
    print("final", summary, "sha", digest, flush=True)


if __name__ == "__main__":
    main()
