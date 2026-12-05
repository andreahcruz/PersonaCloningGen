"""Add X accepts until the review batch has 100. Does not change prompts."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_review_batch as batch
from verify_topic import PRIMARY_MODEL

OUT = batch.OUT
TARGET = 100
SEED = 602
DRAW = 50


def main() -> None:
    kept = [json.loads(line) for line in (OUT / "review_candidates.jsonl").open(encoding="utf-8") if line.strip()]
    used_ids = {row["source_document_id"] for row in kept}
    used_groups = {row["group_id"] for row in kept}
    norms = [batch.norm_body(row["body"]) for row in kept]
    admitted = [json.loads(line) for line in batch.ADMITTED.open(encoding="utf-8") if line.strip()]
    by_id = {row["id"]: row for row in admitted}
    held = batch.blocked_groups(admitted)
    meta = batch.metadata()
    pool = []
    for row in admitted:
        if row.get("source") != "x" or row.get("split") != "train":
            continue
        if row["id"] in used_ids or row["group_id"] in used_groups or row["group_id"] in held:
            continue
        content = batch.classify(row["body"], row)
        if content["content_class"] not in batch.CLASSES["x"] or not content["topic_eligible"]:
            continue
        pool.append((row, content))
    random.Random(SEED).shuffle(pool)
    pool = pool[:DRAW]
    have = sum(row["platform"] == "x" for row in kept)
    print("x have", have, "pool", len(pool), flush=True)
    for row, content in pool:
        if have >= TARGET:
            break
        if row["id"] in used_ids or row["group_id"] in used_groups or batch.too_close(row["body"], norms):
            continue
        generated = batch.generator.ollama(PRIMARY_MODEL, row["body"])
        label = batch.generator.apply_label(row["body"], content, generated["parsed"])
        decision = None
        reasons, note, version = [], "", None
        if label.get("topic_accept"):
            checked = batch.verify(row["body"], label["topic"])
            verdict = batch.normalize(checked["parsed"])
            decision = verdict["verifier_decision"]
            reasons = verdict["verifier_reasons"]
            note = verdict["verifier_note"]
            version = verdict["verifier_version"]
        print(row["id"], label.get("topic") or label.get("abstain_rule"), decision, flush=True)
        if decision != "ACCEPT":
            continue
        packed = {
            **row, **content, **label,
            "source_document_id": row["id"],
            "words": len(row["body"].split()),
            "verifier_decision": decision,
            "verifier_reasons": reasons,
            "verifier_note": note,
            "verifier_version": version,
            "generator_prompt_version": batch.generator.PROMPT_VERSION,
            "generator_prompt_sha256": batch.generator.prompt_sha(),
            "verifier_prompt_sha256": batch.prompt_sha(),
        }
        item = batch.candidate_from(packed, meta, "generated-for-review")
        kept.append(item)
        used_ids.add(item["source_document_id"])
        used_groups.add(item["group_id"])
        norms.append(batch.norm_body(item["body"]))
        have += 1
    final = batch.assign_ids(kept)
    with (OUT / "review_candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row in final:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / "review_candidates.json").write_text(json.dumps(final, ensure_ascii=False), encoding="utf-8")
    print("x", have, "n", len(final), "sha", hashlib.sha256((OUT / "review_candidates.jsonl").read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
