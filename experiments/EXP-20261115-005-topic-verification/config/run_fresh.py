"""Draw and label a fresh sample. The protocol file is written before any label."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

from classify_content import VERSION as CLASS_VERSION, classify
from verify_topic import PRIMARY_MODEL, VERSION as VERIFY_VERSION, normalize, ollama as verify, prompt_sha

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
PRIOR_LABEL = ROOT / "experiments/EXP-20261115-004-social-label-readiness/config"
sys.path.insert(0, str(PRIOR_LABEL))
import label_social_v4 as generator  # noqa: E402

ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
SEED = 501
QUOTAS = {
    "linkedin": {"authentic_question": 4, "personal_anecdote": 16, "original_argument": 50},
    "x": {"original_argument": 20, "short_observation": 20, "authentic_question": 15, "personal_anecdote": 15},
}
EXCLUDE_PATHS = [
    ROOT / "experiments/EXP-20261114-005-authentic-writing-phase1/SOCIAL_LABEL_PILOT.jsonl",
    ROOT / "experiments/EXP-20261114-005-authentic-writing-phase1/SOCIAL_LABEL_PILOT_RERUN.jsonl",
    ROOT / "experiments/EXP-20261114-005-authentic-writing-phase1/SOCIAL_LABEL_VALIDATION.jsonl",
    ROOT / "experiments/EXP-20261115-003-expanded-coverage-proposal/REGRESSION_LABELS.jsonl",
    ROOT / "experiments/EXP-20261115-003-expanded-coverage-proposal/FRESH_V3_LABELS.jsonl",
    ROOT / "experiments/EXP-20261115-004-social-label-readiness/REGRESSION_LABELS.jsonl",
    ROOT / "experiments/EXP-20261115-004-social-label-readiness/FRESH_V4_LABELS.jsonl",
    ROOT / "experiments/EXP-20261115-004-social-label-readiness/raw/dev_spotcheck.jsonl",
]


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def excluded() -> set[str]:
    found = set()
    for path in EXCLUDE_PATHS:
        for row in read_jsonl(path):
            found.add(row.get("source_document_id") or row.get("id"))
    return {item for item in found if item}


def select(rows: list[dict]) -> list[dict]:
    blocked = excluded()
    rng = random.Random(SEED)
    pools: dict[tuple[str, str], list] = {}
    for row in rows:
        if row["id"] in blocked or row["split"] != "train" or row["source"] not in QUOTAS:
            continue
        content = classify(row["body"], row)
        if not content["topic_eligible"]:
            continue
        pools.setdefault((row["source"], content["content_class"]), []).append((row, content))
    selected = []
    for source, quotas in QUOTAS.items():
        shortfall = 0
        for content_class, quota in quotas.items():
            pool = pools.get((source, content_class), [])
            rng.shuffle(pool)
            take = pool[:quota]
            shortfall += quota - len(take)
            for row, content in take:
                item = dict(row)
                item["content"] = content
                selected.append(item)
        if shortfall:
            used = {item["id"] for item in selected}
            filler = pools.get((source, "original_argument"), [])
            for row, content in filler:
                if shortfall <= 0:
                    break
                if row["id"] in used:
                    continue
                item = dict(row)
                item["content"] = content
                selected.append(item)
                shortfall -= 1
    for index, item in enumerate(selected, 1):
        item["pilot_id"] = f"v5-{item['source']}-{index:03d}"
    return selected


def write_protocol(n: int) -> None:
    protocol = {
        "written_before_fresh_labels": True,
        "seed": SEED,
        "quotas": QUOTAS,
        "selected_rows": n,
        "classifier_version": CLASS_VERSION,
        "generator_prompt_version": generator.PROMPT_VERSION,
        "generator_prompt_sha256": generator.prompt_sha(),
        "verifier_version": VERIFY_VERSION,
        "verifier_prompt_sha256": prompt_sha(),
        "model": PRIMARY_MODEL,
        "temperature": 0,
        "pass_rule": "At least 95 percent of verifier-accepted labels are auditor-supported, and none reverses stance, negation, or a comparison. The verifier is not ground truth.",
        "frozen_after": "No prompt or classifier edit after FRESH_VERIFIED.jsonl is written.",
    }
    (OUT / "config" / "validation_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


def main() -> None:
    rows = [json.loads(line) for line in ADMITTED.open(encoding="utf-8") if line.strip()]
    selected = select(rows)
    manifest = OUT / "raw" / "fresh_sample_manifest.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        with manifest.open("w", encoding="utf-8") as handle:
            for item in selected:
                handle.write(json.dumps({
                    "pilot_id": item["pilot_id"],
                    "source_document_id": item["id"],
                    "source": item["source"],
                    "content_class": item["content"]["content_class"],
                    "group_id": item["group_id"],
                    "split": item["split"],
                    "seed": SEED,
                }) + "\n")
        write_protocol(len(selected))
    by_pilot = {item["pilot_id"]: item for item in selected}
    public = OUT / "FRESH_VERIFIED.jsonl"
    packet = OUT / "raw" / "fresh_verified_packets.jsonl"
    done = {row["pilot_id"] for row in read_jsonl(public)}
    order = [json.loads(line)["pilot_id"] for line in manifest.open(encoding="utf-8")]
    print("sample", len(order), "done", len(done), "verifier", prompt_sha(), flush=True)
    with public.open("a", encoding="utf-8") as public_handle, packet.open("a", encoding="utf-8") as packet_handle:
        for pilot_id in order:
            if pilot_id in done:
                continue
            row = by_pilot[pilot_id]
            generated = generator.ollama(PRIMARY_MODEL, row["body"])
            label = generator.apply_label(row["body"], row["content"], generated["parsed"])
            verdict = {
                "verifier_version": None,
                "verifier_decision": None,
                "verifier_reasons": [],
                "verifier_note": "",
                "training_candidate": False,
                "verifier_model": None,
                "verifier_prompt_sha256": None,
            }
            raw_verifier = None
            if label.get("topic_accept"):
                checked = verify(row["body"], label["topic"])
                raw_verifier = checked["parsed"]
                verdict = normalize(checked["parsed"])
                verdict["verifier_model"] = checked["model"]
                verdict["verifier_prompt_sha256"] = prompt_sha()
                verdict["training_candidate"] = verdict["verifier_decision"] == "ACCEPT"
            record = {
                "pilot_id": pilot_id,
                "source_document_id": row["id"],
                "source": row["source"],
                "source_line": row["source_line"],
                "group_id": row["group_id"],
                "split": row["split"],
                "source_sha256": row["body_sha256"],
                "words": len(row["body"].split()),
                "authorship": row.get("authorship"),
                "generator_model": generated["model"],
                "generator_prompt_version": generator.PROMPT_VERSION,
                "generator_prompt_sha256": generator.prompt_sha(),
                "classifier_version": CLASS_VERSION,
                **row["content"],
                **label,
                "proposed_instruction": generator.instruction_for(row["source"], label) if verdict["training_candidate"] else None,
                **verdict,
            }
            public_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            public_handle.flush()
            packet_handle.write(json.dumps({**record, "body": row["body"], "raw_generator": generated["raw"], "raw_verifier": raw_verifier}, ensure_ascii=False) + "\n")
            packet_handle.flush()
            print(pilot_id, label.get("topic") or label.get("abstain_rule"), verdict["verifier_decision"], flush=True)
    digest = hashlib.sha256(public.read_bytes()).hexdigest()
    print("wrote FRESH_VERIFIED.jsonl", "sha", digest, flush=True)


if __name__ == "__main__":
    main()
