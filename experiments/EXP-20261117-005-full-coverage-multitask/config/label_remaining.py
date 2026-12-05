"""Label train social posts that have no existing topic decision.

Reuses social-label-v4 and one EXP-20261115-007 check. Resumable by source id.
Does not relabel a row already in the EXP-20261116-003 journal.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EXP4 = ROOT / "experiments/EXP-20261115-004-social-label-readiness/config"
EXP7 = ROOT / "experiments/EXP-20261115-007-automated-topic-repair/config"
sys.path.insert(0, str(EXP4))
sys.path.insert(0, str(EXP7))

import label_social_v4 as generator  # noqa: E402
import pipeline  # noqa: E402

generator.PRIMARY_MODEL = "qwen2.5:14b"
pipeline.GENERATOR_MODEL = "qwen2.5:14b"
pipeline.VERIFIER_MODEL = "qwen2.5:14b"

ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
CLASSES = ROOT / "experiments/EXP-20261115-004-social-label-readiness/raw/train_social_classes.jsonl"
JOURNAL = ROOT / "experiments/EXP-20261116-003-expanded-topic-sft/raw/label_journal.jsonl"
OUT = EXP / "raw" / "new_social_labels.jsonl"
ELIGIBLE = {"original_argument", "short_observation", "authentic_question", "personal_anecdote"}
OLLAMA = "http://127.0.0.1:11434/api/chat"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def chat(system: str, user: str, num_predict: int) -> dict:
    payload = {
        "model": "qwen2.5:14b",
        "stream": False,
        "format": "json",
        "keep_alive": "30m",
        "think": False,
        "options": {"temperature": 0, "num_predict": num_predict},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    request = urllib.request.Request(
        OLLAMA, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = json.loads(response.read().decode("utf-8"))
    raw = body["message"]["content"]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {}
    return {"parsed": parsed, "model": body.get("model", "qwen2.5:14b")}


def one_pass(post: str, content: dict) -> dict:
    generated = chat(generator.PROMPT, post, 160)
    parsed = generated["parsed"]
    gated = generator.apply_label(post, content, parsed)
    raw_topic = parsed.get("topic") if isinstance(parsed, dict) else ""
    if not isinstance(raw_topic, str):
        raw_topic = ""
    raw_topic = raw_topic.strip().rstrip(".")
    record = {
        "generator_model": generated["model"],
        "generator_prompt_version": generator.PROMPT_VERSION,
        "generator_prompt_sha256": generator.prompt_sha(),
        "repair_count": 0,
        "human_approved": False,
        "num_predict": 160,
    }
    if not raw_topic:
        record.update(decision="uncertain", topic=None, reason=gated.get("abstain_rule") or "model_abstain")
        return record
    checked = pipeline.inspect(post, gated.get("topic") or raw_topic, content)
    if checked["route"] == "accept" and gated.get("topic_accept"):
        record.update(decision="accepted_original", topic=gated["topic"], reason=None)
        return record
    if checked["route"] == "reject":
        record.update(decision="rejected", topic=None, reason=",".join(checked["stage_reasons"]))
        return record
    revised = pipeline.repair_topic(post, gated.get("topic") or raw_topic, checked["stage_reasons"], checked["verifier_note"])
    record["repair_count"] = 1
    repaired = generator.apply_label(post, content, {"topic": revised["topic"], "abstain": revised["abstain"]})
    if not repaired.get("topic_accept"):
        record.update(decision="uncertain", topic=None, reason=repaired.get("abstain_rule") or "repair_not_usable")
        return record
    second = pipeline.inspect(post, repaired["topic"], content)
    if second["route"] == "accept":
        record.update(decision="accepted_after_one_correction", topic=repaired["topic"], reason=None)
        return record
    if second["route"] == "reject":
        record.update(decision="rejected", topic=None, reason=",".join(second["stage_reasons"]))
        return record
    record.update(decision="uncertain", topic=None, reason=",".join(second["stage_reasons"]) or "still_uncertain")
    return record


def instruction_for(source: str, topic: str) -> str:
    name = {"linkedin": "LinkedIn post", "x": "X post"}[source]
    return f"Write a {name} in the style of Jason Lemkin about: {topic}"


def main() -> None:
    admitted = {}
    families: dict[str, set[str]] = {}
    for row in read_jsonl(ADMITTED):
        families.setdefault(row["group_id"], set()).add(row["split"])
        if row.get("split") == "train":
            admitted[row["id"]] = row
    classes = {row["id"]: row for row in read_jsonl(CLASSES)}
    prior = {row["source_document_id"] for row in read_jsonl(JOURNAL)}
    done = {}
    if OUT.is_file():
        for row in read_jsonl(OUT):
            done[row["source_document_id"]] = row
    pending = []
    for source_id, cls in classes.items():
        if cls.get("content_class") not in ELIGIBLE or cls.get("split") != "train":
            continue
        body = admitted.get(source_id)
        if body is None or source_id in prior or source_id in done:
            continue
        other = families[body["group_id"]] - {"train"}
        if other:
            continue
        pending.append((source_id, cls, body))
    pending.sort(key=lambda item: item[0])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"pending {len(pending)} already {len(done)}", flush=True)
    with OUT.open("a", encoding="utf-8") as handle:
        for index, (source_id, cls, body) in enumerate(pending, 1):
            content = {
                "content_class": cls["content_class"],
                "style_eligible": cls["style_eligible"],
                "topic_eligible": cls["topic_eligible"],
                "reject_reason": cls.get("reject_reason"),
            }
            started = time.perf_counter()
            outcome = None
            for attempt in range(1, 4):
                try:
                    outcome = one_pass(body["body"], content)
                    break
                except urllib.error.URLError as exc:
                    print(f"retry {attempt} {source_id} {exc!r}", flush=True)
                    time.sleep(5 * attempt)
            if outcome is None:
                print(f"STOP {source_id} after 3 local-model errors", flush=True)
                raise RuntimeError(f"local model failed for {source_id}")
            outcome["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            if outcome.get("topic"):
                outcome["instruction"] = instruction_for(body["source"], outcome["topic"])
            public = {
                "source_document_id": source_id,
                "source": body["source"],
                "group_id": body["group_id"],
                "content_class": cls["content_class"],
                "classifier_version": cls.get("classifier_version"),
                "body_sha256": body["body_sha256"],
                "provenance": "social-label-v4 plus one EXP-20261115-007 repair",
                "disclosed_noise": outcome["decision"].startswith("accepted"),
                "tier": None,
                **outcome,
            }
            handle.write(json.dumps(public, ensure_ascii=False) + "\n")
            handle.flush()
            if index == 1 or index % 25 == 0:
                print(f"{index}/{len(pending)} {source_id} {outcome['decision']} {outcome['elapsed_seconds']}", flush=True)


if __name__ == "__main__":
    main()
