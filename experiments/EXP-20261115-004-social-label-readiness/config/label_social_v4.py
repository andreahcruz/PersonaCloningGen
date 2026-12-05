"""Topic-only labels for posts the content classifier marks topic-eligible.

Development regression and the fresh sample are separate modes. The fresh
sample is drawn once and is not used to edit this prompt.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

from classify_content import classify

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
PRIOR = ROOT / "experiments/EXP-20261114-005-authentic-writing-phase1"
PREVIOUS_FRESH = ROOT / "experiments/EXP-20261115-003-expanded-coverage-proposal"
PRIMARY_MODEL = "qwen2.5:32b"
FALLBACK_MODEL = "qwen2.5:14b"
OLLAMA = "http://127.0.0.1:11434/api/chat"
SEED = 401
PER_CELL = 4
PROMPT_VERSION = "social-label-v4"
PROMPT = """You name one topic for a writing exercise. The post below is the authentic target. Do not rewrite it.

Return JSON with these keys only:
- topic: a short subject a user might type before the post exists, or null
- abstain: true when no useful topic is supported by the post
- ambiguity: one short sentence, or an empty string
- risks: an array of short strings

Rules:
- Name the subject. Do not retell the post, list its examples, or give its advice.
- Do not invent companies, numbers, or positions that are not in the post.
- Do not put a statistic, a percentage, a dollar figure, or the concluding recommendation into the topic.
- When the post distinguishes two sides, the topic must name the distinction and must not pick the side the author rejects.
- If the author says some roles stay with the founder and other duties should be handed off, the topic is which founder duties stay and which are handed off. It is not a recommendation to hand off the duties the author says to keep, and it is not the vague phrase "founder roles."
- Do not abstain only because the post is short, informal, or built around a number. A named company, a workplace behavior, a personal working state, a tool preference, or a follow-up rule is enough of a subject. Name that subject and leave the figures and the last line out. Abstain only when the subject itself is missing.
- Abstain when the subject is only a pronoun with no referent, or when the post is an advertisement, job notice, event schedule, speaker list, or a pointer to another page.
- Abstain when the only honest topic is a generic slogan such as business growth, leadership, marketing strategy, personal journey, or traffic.
- Do not return an angle, a title, or a summary of the conclusion.
"""
VAGUE = {
    "sales and marketing strategies",
    "digital marketing strategies",
    "saas business challenges",
    "personal journey",
    "traffic",
    "business growth",
    "leadership lessons",
    "leadership",
    "marketing",
    "growth",
    "sales",
    "business",
    "strategy",
    "startups",
    "saas",
}
PROMO_TOPIC = re.compile(
    r"(?i)\b(?:job opportunity|job opening|we're hiring|event schedule|speaker lineup|"
    r"conference schedule|save the date)\b"
)
LEAK = re.compile(r"%")
RESULT_LEAK = re.compile(
    r"(?i)(?:\$\s*\d|\b\d{3,}\b).{0,30}\b(?:grew|growth|revenue|replaced|arr)\b"
    r"|\b(?:grew|growth|revenue|replaced|arr)\b.{0,30}(?:\$\s*\d|\b\d{3,}\b)"
)
CLASSES = [
    "original_argument",
    "short_observation",
    "authentic_question",
    "personal_anecdote",
    "link_pointer",
    "promotion",
    "job_ad",
    "event_schedule",
    "ambiguous",
    "repost_or_quote",
]


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def prompt_sha() -> str:
    return hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()


def load_train_social() -> list[dict]:
    rows = []
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") == "train" and row.get("source") in {"x", "linkedin"}:
                rows.append(row)
    return rows


def excluded_ids() -> set[str]:
    found = set()
    for path in (
        PRIOR / "SOCIAL_LABEL_PILOT.jsonl",
        PRIOR / "SOCIAL_LABEL_PILOT_RERUN.jsonl",
        PRIOR / "SOCIAL_LABEL_VALIDATION.jsonl",
        PREVIOUS_FRESH / "REGRESSION_LABELS.jsonl",
        PREVIOUS_FRESH / "FRESH_V3_LABELS.jsonl",
        OUT / "raw" / "dev_spotcheck.jsonl",
    ):
        for row in read_jsonl(path):
            found.add(row.get("source_document_id") or row.get("id"))
    return {item for item in found if item}


def ollama(model: str, post: str) -> dict:
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": 0, "num_predict": 300},
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": post},
        ],
    }
    request = urllib.request.Request(
        OLLAMA,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = json.loads(response.read().decode("utf-8"))
    parsed = json.loads(body["message"]["content"])
    return {"parsed": parsed, "raw": body["message"]["content"], "model": body.get("model", model)}


def apply_label(body: str, content: dict, parsed: dict | None) -> dict:
    label = {
        "topic": None,
        "abstain": True,
        "ambiguity": "",
        "risks": [],
        "abstain_rule": None,
        "angle": None,
    }
    if not content["topic_eligible"]:
        label["abstain_rule"] = content["reject_reason"]
        label["topic_accept"] = False
        return label
    if parsed is None:
        label["abstain_rule"] = "not_labeled"
        label["topic_accept"] = False
        return label
    topic = parsed.get("topic")
    risks = parsed.get("risks") or []
    if isinstance(risks, str):
        risks = [risks]
    label["risks"] = [str(item) for item in risks]
    label["ambiguity"] = str(parsed.get("ambiguity") or "")
    if not isinstance(topic, str) or not topic.strip():
        label["abstain_rule"] = "model_abstain"
        label["topic_accept"] = False
        return label
    topic = topic.strip().rstrip(".")
    lowered = topic.lower()
    if lowered in VAGUE or len(topic.split()) < 3:
        label["abstain_rule"] = "vague_topic"
    elif PROMO_TOPIC.search(topic):
        label["abstain_rule"] = "promo_topic"
    elif LEAK.search(topic) or RESULT_LEAK.search(topic):
        label["abstain_rule"] = "answer_leak"
    else:
        label["topic"] = topic
        label["abstain"] = False
        label["topic_accept"] = True
        return label
    label["abstain"] = True
    label["topic"] = None
    label["topic_accept"] = False
    return label


def instruction_for(medium: str, label: dict) -> str | None:
    if not label.get("topic_accept") or not label.get("topic"):
        return None
    name = {"x": "X post", "linkedin": "LinkedIn post"}[medium]
    return f"Write a complete {name} in the style of Jason Lemkin about: {label['topic']}."


def load_model(probe: str) -> str:
    model = PRIMARY_MODEL
    try:
        ollama(model, probe[:500])
    except Exception as error:
        model = FALLBACK_MODEL
        (OUT / "raw" / "label_model_fallback.json").write_text(
            json.dumps({"primary": PRIMARY_MODEL, "fallback": model, "error": str(error)}, indent=2),
            encoding="utf-8",
        )
        ollama(model, probe[:500])
    return model


def write_records(rows: list[dict], public_name: str, packet_name: str, model: str | None) -> None:
    public = OUT / public_name
    packet = OUT / "raw" / packet_name
    packet.parent.mkdir(parents=True, exist_ok=True)
    done = {row["pilot_id"] for row in read_jsonl(public)}
    with public.open("a", encoding="utf-8") as public_handle, packet.open("a", encoding="utf-8") as packet_handle:
        for row in rows:
            if row["pilot_id"] in done:
                continue
            content = row["content"]
            parsed = None
            used_model = None
            if content["topic_eligible"]:
                result = ollama(model, row["body"])
                parsed = result["parsed"]
                used_model = result["model"]
            label = apply_label(row["body"], content, parsed)
            record = {
                "pilot_id": row["pilot_id"],
                "source_document_id": row["id"],
                "source": row["source"],
                "source_line": row["source_line"],
                "group_id": row["group_id"],
                "split": row["split"],
                "source_sha256": row["body_sha256"],
                "words": len(row["body"].split()),
                "authorship": row.get("authorship"),
                "label_model": used_model,
                "label_temperature": 0 if used_model else None,
                "label_prompt_version": PROMPT_VERSION if used_model else None,
                "label_prompt_sha256": prompt_sha() if used_model else None,
                **content,
                **label,
                "proposed_instruction": instruction_for(row["source"], label),
            }
            public_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            public_handle.flush()
            packet_handle.write(json.dumps({**record, "body": row["body"], "raw_label": parsed}, ensure_ascii=False) + "\n")
            packet_handle.flush()
            done.add(row["pilot_id"])
            print(row["pilot_id"], content["content_class"], label.get("abstain_rule") or label.get("topic"), flush=True)
    digest = hashlib.sha256(public.read_bytes()).hexdigest()
    print("wrote", public_name, "n", len(done), "sha", digest, flush=True)


def regression_rows() -> list[dict]:
    wanted = {
        "x-010", "x-050", "x-075", "x-080", "x-091", "fresh-x-015",
        "linkedin-017", "linkedin-025", "linkedin-061", "x-004", "x-001",
    }
    by_pilot = {}
    for name in ("SOCIAL_LABEL_PILOT_RERUN.jsonl", "SOCIAL_LABEL_VALIDATION.jsonl"):
        for row in read_jsonl(PRIOR / name):
            if row["pilot_id"] in wanted:
                by_pilot[row["pilot_id"]] = row["source_document_id"]
    by_id = {row["id"]: row for row in load_train_social()}
    selected = []
    for pilot_id in sorted(wanted):
        source = dict(by_id[by_pilot[pilot_id]])
        source["pilot_id"] = "regression-" + pilot_id
        source["content"] = classify(source["body"], source)
        selected.append(source)
    return selected


def fresh_rows() -> list[dict]:
    blocked = excluded_ids()
    rng = random.Random(SEED)
    pools: dict[tuple[str, str], list[dict]] = {}
    for row in load_train_social():
        if row["id"] in blocked:
            continue
        content = classify(row["body"], row)
        pools.setdefault((row["source"], content["content_class"]), []).append((row, content))
    selected = []
    manifest = OUT / "raw" / "fresh_sample_manifest.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8") as handle:
        for source in ("linkedin", "x"):
            for content_class in CLASSES:
                pool = pools.get((source, content_class), [])
                rng.shuffle(pool)
                for index, (row, content) in enumerate(pool[:PER_CELL], 1):
                    item = dict(row)
                    item["pilot_id"] = f"holdout-{source}-{content_class}-{index:02d}"
                    item["content"] = content
                    selected.append(item)
                    handle.write(json.dumps({
                        "pilot_id": item["pilot_id"],
                        "source_document_id": row["id"],
                        "source": source,
                        "content_class": content_class,
                        "group_id": row["group_id"],
                        "split": row["split"],
                        "seed": SEED,
                    }) + "\n")
    return selected


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in {"regression", "fresh"}:
        raise SystemExit("usage: label_social_v4.py regression|fresh")
    if mode == "regression":
        selected = regression_rows()
        public, packet = "REGRESSION_LABELS.jsonl", "regression_packets.jsonl"
    else:
        selected = fresh_rows()
        public, packet = "FRESH_V4_LABELS.jsonl", "fresh_v4_packets.jsonl"
        print("fresh sample", len(selected), "topic-eligible", sum(row["content"]["topic_eligible"] for row in selected), flush=True)
    probe = next(row["body"] for row in selected if row["content"]["topic_eligible"])
    model = load_model(probe)
    write_records(selected, public, packet, model)


if __name__ == "__main__":
    main()
