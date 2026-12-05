"""Stratified metadata-only topic labels for admitted train X and LinkedIn posts.

Does not rewrite author text, does not label validation or test rows, and does not
start training. Labels are stored separately from source bodies.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
CLEAN = {
    "x": ROOT / "data/cleaned/jasonlk_originals.jsonl",
    "linkedin": ROOT / "data/cleaned/jasonlemkinlinkedin.jsonl",
}
SEED = 298
TARGET = {"x": 100, "linkedin": 100}
PRIMARY_MODEL = "qwen2.5:32b"
FALLBACK_MODEL = "qwen2.5:14b"
OLLAMA = "http://127.0.0.1:11434/api/chat"

PROMPT = """You label training instructions for an author-style writing app.
The post below is the authentic target. Do not rewrite, paraphrase, shorten, or improve it.

Return JSON with these keys only:
- topic: a concise subject a real user might ask the app to write about, or null
- angle: the central argument, or null when no single argument is clear
- reliable: true only when the topic is supported by the post
- abstain: true when the post lacks enough context for a reliable label
- ambiguity: one short sentence, or an empty string
- risks: an array of short strings

Rules:
- The topic is a subject a user would type. It must not retell the post, list its examples, or include its numbers, company names, or punch line.
- Do not invent companies, statistics, claims, or positions. Do not infer an argument the post does not state.
- Abstain when the post is only a link, a title plus a link, or a pointer to another page.
- Abstain when the post is a pure promotion, an event listing, a ticket sale, or a job ad.
- Abstain on a fragment, a reply-shaped line, or a post that depends on missing context.
- Leave angle null unless the post itself states that argument. If you are not sure, use null.
- Leave angle null when the post has fewer than 40 words.
- Use null for topic when you abstain.
"""
PROMPT_VERSION = "social-label-v2"
LINK_CONTENT_WORDS = 12
PROMO_RE = re.compile(r"(?i)\b(?:join us|register|tickets|we.?re hiring|now hiring|save the date)\b|saastra?i")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def words(text: str) -> int:
    return len(text.split())


def quartile(values: list[int], value: int) -> str:
    ordered = sorted(values)
    cuts = [ordered[max(0, round(q * (len(ordered) - 1)))] for q in (0.25, 0.5, 0.75)]
    if value <= cuts[0]:
        return "q1"
    if value <= cuts[1]:
        return "q2"
    if value <= cuts[2]:
        return "q3"
    return "q4"


def flags(medium: str, source: dict, body: str) -> dict:
    return {
        "is_reply": bool(source.get("is_reply")),
        "is_repost_or_quote": bool(source.get("is_repost_or_quote")) or bool(re.match(r"(?i)^RT\s+@", body)),
        "ellipsis_ending": bool(re.search(r"(?:\.\.\.|\u2026)\s*$", body)),
        "has_url": bool(re.search(r"https?://|t\.co/", body)),
        "promo_event": bool(re.search(r"(?i)saastra?i|join us|register|tickets", body)),
        "author": source.get("author"),
        "author_source": source.get("author_source"),
        "username": source.get("username"),
        "created_at": source.get("created_at") or source.get("published_text"),
        "source_url": source.get("url"),
        "title": source.get("title") or "",
    }


def load_candidates():
    cleaned = {}
    for medium, path in CLEAN.items():
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if line.strip():
                    cleaned[(medium, line_no)] = json.loads(line)
    rows = []
    for row in read_jsonl(ADMITTED):
        if row.get("split") != "train" or row.get("source") not in CLEAN:
            continue
        source = cleaned[(row["source"], int(row["source_line"]))]
        body = row["body"]
        item = {
            "source_document_id": row["id"],
            "source": row["source"],
            "source_file": row["source_file"],
            "source_line": row["source_line"],
            "group_id": row["group_id"],
            "split": row["split"],
            "source_sha256": row["body_sha256"],
            "authorship": row.get("authorship"),
            "words": words(body),
            "body": body,
            **flags(row["source"], source, body),
        }
        rows.append(item)
    return rows


def allocate(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    word_values = [row["words"] for row in rows]
    groups = defaultdict(list)
    for row in rows:
        if row["is_reply"] or row["is_repost_or_quote"]:
            stratum = "reply_or_repost"
        else:
            stratum = "|".join([
                quartile(word_values, row["words"]),
                "url" if row["has_url"] else "no_url",
                "ellipsis" if row["ellipsis_ending"] else "complete_ending",
                "promo" if row["promo_event"] else "not_promo",
                row["authorship"] or "unknown",
            ])
        row["stratum"] = stratum
        groups[stratum].append(row)
    # Largest-remainder proportional sample, with one seat for every nonempty stratum until n is spent.
    sizes = {key: len(value) for key, value in groups.items()}
    total = sum(sizes.values())
    raw = {key: n * size / total for key, size in sizes.items()}
    chosen = {key: 1 if size and n >= len(sizes) else 0 for key, size in sizes.items()}
    if sum(chosen.values()) > n:
        chosen = {key: 0 for key in sizes}
    leftover = n - sum(chosen.values())
    remainders = sorted(((raw[key] - int(raw[key]), key) for key in sizes), reverse=True)
    base = {key: min(sizes[key], chosen[key] + int(raw[key])) for key in sizes}
    # Recalculate from quotas that respect caps.
    quotas = {key: min(sizes[key], int(raw[key])) for key in sizes}
    leftover = n - sum(quotas.values())
    for _fraction, key in remainders:
        if leftover <= 0:
            break
        if quotas[key] < sizes[key]:
            quotas[key] += 1
            leftover -= 1
    while leftover > 0:
        key = max(sizes, key=lambda item: sizes[item] - quotas[item])
        if quotas[key] >= sizes[key]:
            break
        quotas[key] += 1
        leftover -= 1
    picked = []
    for key, quota in quotas.items():
        pool = groups[key][:]
        rng.shuffle(pool)
        picked.extend(pool[:quota])
    rng.shuffle(picked)
    return picked[:n]


def ollama(model: str, post: str) -> dict:
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": 0, "num_predict": 400},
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
    content = body["message"]["content"]
    parsed = json.loads(content)
    return {"parsed": parsed, "raw": content, "eval_count": body.get("eval_count"), "model": body.get("model", model)}


def content_words(body: str) -> list[str]:
    stripped = re.sub(r"https?://\S+|t\.co/\S+", " ", body)
    return [word for word in stripped.split() if word]


def apply_rules(body: str, label: dict) -> dict:
    """Mechanical gates. The author text is not modified."""
    label = dict(label)
    label["abstain_rule"] = None
    label["angle_suppressed"] = None
    words_n = words(body)
    if label.get("angle") and words_n < 40:
        label["angle"] = None
        label["angle_suppressed"] = "under_40_words"
    leftover = content_words(body)
    has_link = bool(re.search(r"https?://|t\.co/", body))
    if has_link and len(leftover) < LINK_CONTENT_WORDS:
        label["abstain"] = True
        label["reliable"] = False
        label["topic"] = None
        label["angle"] = None
        label["abstain_rule"] = "link_only"
    elif PROMO_RE.search(body) and words_n < 80:
        label["abstain"] = True
        label["reliable"] = False
        label["topic"] = None
        label["angle"] = None
        label["abstain_rule"] = "pure_promotion"
    return label


def normalize(parsed: dict) -> dict:
    risks = parsed.get("risks") or []
    if isinstance(risks, str):
        risks = [risks]
    topic = parsed.get("topic")
    angle = parsed.get("angle")
    abstain = bool(parsed.get("abstain"))
    reliable = bool(parsed.get("reliable")) and not abstain and bool(topic)
    if abstain:
        topic = None
        reliable = False
    return {
        "topic": topic if isinstance(topic, str) and topic.strip() else None,
        "angle": angle if isinstance(angle, str) and angle.strip() else None,
        "reliable": reliable,
        "abstain": abstain or not reliable,
        "ambiguity": str(parsed.get("ambiguity") or ""),
        "risks": [str(item) for item in risks],
    }


def instruction_for(medium: str, label: dict) -> str | None:
    if label["abstain"] or not label["topic"]:
        return None
    name = {"x": "X post", "linkedin": "LinkedIn post"}[medium]
    text = f"Write a complete {name} in the style of Jason Lemkin about: {label['topic'].strip().rstrip('.')}."
    if label.get("angle"):
        text += f"\nAngle: {label['angle'].strip()}"
    return text


def label_rows(rows: list[dict], model: str, public_name: str, packet_name: str) -> None:
    """Append one record at a time so a stopped run can continue."""
    public = OUT / public_name
    packet = OUT / "raw" / packet_name
    packet.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if public.exists():
        done = {prior["pilot_id"] for prior in read_jsonl(public)}
    prompt_sha = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
    with public.open("a", encoding="utf-8") as public_handle, packet.open("a", encoding="utf-8") as packet_handle:
        for row in rows:
            if row["pilot_id"] in done:
                continue
            result = ollama(model, row["body"])
            label = apply_rules(row["body"], normalize(result["parsed"]))
            record = {
                "pilot_id": row["pilot_id"],
                "source_document_id": row["source_document_id"],
                "source_file": row["source_file"],
                "source_line": row["source_line"],
                "group_id": row["group_id"],
                "split": row["split"],
                "source_sha256": row["source_sha256"],
                "format": row["source"],
                "stratum": row.get("stratum"),
                "words": row["words"],
                "authorship": row["authorship"],
                "is_reply": row["is_reply"],
                "is_repost_or_quote": row["is_repost_or_quote"],
                "ellipsis_ending": row["ellipsis_ending"],
                "has_url": row["has_url"],
                "promo_event": row["promo_event"],
                "original_title": row["title"],
                "label_model": result["model"],
                "label_temperature": 0,
                "label_prompt_version": PROMPT_VERSION,
                "label_prompt_sha256": prompt_sha,
                **label,
                "proposed_instruction": instruction_for(row["source"], label),
            }
            public_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            public_handle.flush()
            packet_handle.write(json.dumps({**record, "body": row["body"], "raw_label": result["raw"]}, ensure_ascii=False) + "\n")
            packet_handle.flush()
            done.add(row["pilot_id"])
            print(row["pilot_id"], record.get("abstain_rule") or ("abstain" if label["abstain"] else "labeled"), flush=True)
    digest = hashlib.sha256(public.read_bytes()).hexdigest()
    print("wrote", public_name, "n", len(done), "sha", digest, flush=True)


def load_model(candidates: list[dict]) -> str:
    model = PRIMARY_MODEL
    probe = min(candidates, key=lambda row: row["words"])
    try:
        ollama(model, probe["body"][:500])
    except Exception as error:
        model = FALLBACK_MODEL
        (OUT / "raw" / "label_model_fallback.json").write_text(
            json.dumps({"primary": PRIMARY_MODEL, "fallback": FALLBACK_MODEL, "error": str(error)}, indent=2),
            encoding="utf-8",
        )
        ollama(model, probe["body"][:500])
    return model


def rows_for_v1() -> list[dict]:
    wanted = {row["pilot_id"]: row for row in read_jsonl(OUT / "SOCIAL_LABEL_PILOT.jsonl")}
    by_id = {row["source_document_id"]: row for row in load_candidates()}
    ordered = []
    for pilot_id, prior in wanted.items():
        source = by_id[prior["source_document_id"]]
        source = dict(source)
        source["pilot_id"] = pilot_id
        source["stratum"] = prior.get("stratum")
        ordered.append(source)
    return ordered


def fresh_rows(excluded: set[str]) -> list[dict]:
    rng = random.Random(SEED + 1)
    rows = [row for row in load_candidates() if row["source_document_id"] not in excluded]
    selected = []
    by_medium = {medium: [row for row in rows if row["source"] == medium] for medium in TARGET}
    for medium, target in TARGET.items():
        picked = allocate(by_medium[medium], min(target, len(by_medium[medium])), rng)
        for index, row in enumerate(picked, 1):
            row["pilot_id"] = f"fresh-{medium}-{index:03d}"
            selected.append(row)
    return selected


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in {"rerun", "fresh"}:
        raise SystemExit("usage: label_social_pilot.py rerun|fresh")
    if mode == "rerun":
        selected = rows_for_v1()
        public, packet = "SOCIAL_LABEL_PILOT_RERUN.jsonl", "pilot_rerun_packets.jsonl"
    else:
        excluded = {row["source_document_id"] for row in read_jsonl(OUT / "SOCIAL_LABEL_PILOT.jsonl")}
        selected = fresh_rows(excluded)
        public, packet = "SOCIAL_LABEL_VALIDATION.jsonl", "pilot_validation_packets.jsonl"
    model = load_model(selected)
    label_rows(selected, model, public, packet)


if __name__ == "__main__":
    main()
