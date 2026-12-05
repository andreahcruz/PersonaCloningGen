"""Freeze 24 test-family prompts before any generation. CPU only."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
RELABEL_ASSIGNMENTS = ROOT / "experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl"
GOLD_EXPOSURE = ROOT / "experiments/EXP-20261108-003-gold-exposure-review"
VALIDATION = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/validation_proposal.jsonl"
GOLD_EVAL = ROOT / "data/openai_ft/lemkin_gold_eval.jsonl"
MULTITASK_ADAPTER = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
RELABEL_ADAPTER = ROOT / "host_finetune/output/lemkin_lora_relabel/adapter_model.safetensors"
EXPECTED_MULTITASK = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
GROUP = re.compile(r'"group_id"\s*:\s*"([0-9a-f]{64})"')

STRATA = (
    {"stratum": "x", "source": "x", "medium": "x", "format": "x_post", "requested_words": [20, 60], "max_new_tokens": 192,
     "prompt": "Write an X post in the style of Jason Lemkin about: {topic}\nLength: about 20 to 60 words."},
    {"stratum": "linkedin", "source": "linkedin", "medium": "linkedin", "format": "linkedin_post", "requested_words": [80, 180], "max_new_tokens": 400,
     "prompt": "Write a LinkedIn post in the style of Jason Lemkin about: {topic}\nLength: about 80 to 180 words."},
    {"stratum": "blog_article", "source": "blog", "medium": "blog", "format": "blog_article", "requested_words": [600, 1100], "max_new_tokens": 1700, "min_body_words": 500,
     "prompt": "Write a complete blog post in the style of Jason Lemkin about: {topic}\nLength: about 600 to 1100 words. End the article when the argument is complete."},
    {"stratum": "blog_opening", "source": "blog", "medium": "blog", "format": "blog_opening", "requested_words": [80, 180], "max_new_tokens": 400, "min_body_words": 200,
     "prompt": "Write the opening of a blog post in the style of Jason Lemkin about: {topic}\nWrite only the opening, about 80 to 180 words. Do not write the full article."},
)
DECODING = {"seed": 42, "do_sample": True, "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15, "max_seq_length": 4096, "num_return_sequences": 1, "retrieval": False}
EXAMPLE_RULE = "For each stratum, the representative family is the minimum group_id. Long-form display uses the first 120 words, 80 words centered at the midpoint, and the last 80 words."


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def gold_groups():
    found = set()
    for path in GOLD_EXPOSURE.rglob("*"):
        if path.suffix.lower() not in {".json", ".jsonl", ".md"} or path.stat().st_size > 80_000_000:
            continue
        found.update(GROUP.findall(path.read_text(encoding="utf-8", errors="ignore")))
    return found


def relabel_train_groups():
    groups = set()
    with RELABEL_ASSIGNMENTS.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == "train" and row.get("group_id"):
                groups.add(row["group_id"])
    return groups


def topic_of(row):
    title = (row.get("title") or row.get("topic") or "").strip()
    body = (row.get("body") or "").strip()
    if not title or title == body or len(title) > 300:
        return None
    return title


def select():
    admitted = load_jsonl(ADMITTED)
    by_group = {}
    for row in admitted:
        by_group.setdefault(row["group_id"], []).append(row)
    blocked = set()
    blocked.update(group for group, rows in by_group.items() if any(row["split"] != "test" for row in rows))
    blocked.update(gold_groups())
    blocked.update(relabel_train_groups())
    gold_topics = {row.get("topic", "").strip().lower() for row in load_jsonl(GOLD_EVAL)}
    for path in (VALIDATION, ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_splits.jsonl"):
        if path.is_file():
            blocked.update(row.get("group_id") for row in load_jsonl(path) if row.get("group_id"))
    eligible_counts = {}
    used = set()
    prompts = []
    for spec in STRATA:
        picked = []
        for group_id in sorted(by_group):
            if group_id in blocked or group_id in used:
                continue
            rows = by_group[group_id]
            if any(row["split"] != "test" for row in rows):
                continue
            row = sorted(rows, key=lambda item: item["id"])[0]
            if row["source"] != spec["source"]:
                continue
            if spec.get("min_body_words") and len((row.get("body") or "").split()) < spec["min_body_words"]:
                continue
            topic = topic_of(row)
            if topic is None or topic.lower() in gold_topics:
                continue
            used.add(group_id)
            picked.append((row, topic))
            if len(picked) == 6:
                break
        eligible_counts[spec["stratum"]] = len(picked)
        for index, (row, topic) in enumerate(picked, start=1):
            prompts.append({
                "id": f"{spec['stratum']}-{index:02d}",
                "stratum": spec["stratum"],
                "medium": spec["medium"],
                "format": spec["format"],
                "group_id": row["group_id"],
                "source_id": row["id"],
                "source": row["source"],
                "split": row["split"],
                "topic": topic,
                "prompt": spec["prompt"].format(topic=topic),
                "requested_words": spec["requested_words"],
                "max_new_tokens": spec["max_new_tokens"],
                "body_sha256": row["body_sha256"],
                "provenance": "EXP-20261111-007 test family; title only; body withheld from the prompt",
            })
    return prompts, eligible_counts, len(blocked)


def main():
    multitask = sha_file(MULTITASK_ADAPTER)
    relabel = sha_file(RELABEL_ADAPTER)
    if multitask != EXPECTED_MULTITASK:
        raise SystemExit(f"checkpoint-250 hash mismatch: {multitask}")
    prompts, counts, blocked = select()
    payload = {
        "schema": "persona-comparison-suite.v1",
        "decoding": DECODING,
        "example_rule": EXAMPLE_RULE,
        "arms": ["base", "relabel", "multitask"],
        "eligible_counts": counts,
        "blocked_group_count": blocked,
        "prompts": prompts,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    out = EXP / "config" / "frozen_suite.json"
    out.write_text(text, encoding="utf-8")
    identity = {
        "multitask_adapter_sha256": multitask,
        "relabel_adapter_sha256": relabel,
        "suite_sha256": sha_text(text),
        "prompt_count": len(prompts),
        "eligible_counts": counts,
        "base_pretraining_independence": False,
    }
    (EXP / "config" / "identities.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(identity, indent=2))
    return identity


if __name__ == "__main__":
    main()
