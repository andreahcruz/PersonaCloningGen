"""Label eligible joint social posts. Does not read reserved article bodies."""
from __future__ import annotations

import json
import pickle
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261201-007-writing-selection/config"))
from rules import keep_topic  # noqa: E402
from taxonomy import BY_ID, TAXONOMY  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
JOINT = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"
URL_RE = re.compile(r"https?://\S+|pic\.twitter\.com/\S+", re.I)
WORD_RE = re.compile(r"[A-Za-z0-9']+")
MIN_WORDS = {"x": 12, "linkedin": 40}
MIN_SCORE = 0.56
MIN_MARGIN = 0.02
PROMO = ("join us!!", "great lineup", "speakers & content", "sign up asap", "register now")


def content_text(text: str) -> str:
    stripped = URL_RE.sub(" ", text or "")
    return " ".join(stripped.split())


def content_words(text: str) -> int:
    return len(WORD_RE.findall(content_text(text)))


def embed(texts: list[str]) -> list[list[float]]:
    body = json.dumps({"model": "nomic-embed-text", "input": texts, "options": {"num_gpu": 0}}).encode()
    request = urllib.request.Request(
        "http://localhost:11434/api/embed",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        payload = json.loads(response.read().decode())
    vectors = payload.get("embeddings") or []
    if len(vectors) != len(texts):
        raise RuntimeError(f"expected {len(texts)} embeddings, got {len(vectors)}")
    return vectors


def cosine(left: list[float], right: list[float]) -> float:
    dot = norm_l = norm_r = 0.0
    for a, b in zip(left, right):
        dot += a * b
        norm_l += a * a
        norm_r += b * b
    if norm_l == 0 or norm_r == 0:
        return 0.0
    return dot / ((norm_l ** 0.5) * (norm_r ** 0.5))


def rank(vector: list[float], prototypes: list[tuple[str, list[float]]]) -> list[tuple[str, float]]:
    scored = [(name, cosine(vector, proto)) for name, proto in prototypes]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def main() -> None:
    posts = []
    for line in JOINT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "persona" and row.get("medium") in {"x", "linkedin"}:
            posts.append(row)
    cache = EXP / "raw/social_embeddings.pkl"
    if cache.is_file():
        stored = pickle.loads(cache.read_bytes())
    else:
        prototypes = embed([item["text"] for item in TAXONOMY])
        vectors = []
        batch = 32
        cleaned = [content_text(row["output"])[:1200] for row in posts]
        for start in range(0, len(cleaned), batch):
            vectors.extend(embed(cleaned[start:start + batch]))
            print(f"embedded {min(start + batch, len(cleaned))}/{len(cleaned)}", flush=True)
        stored = {
            "model": "nomic-embed-text",
            "cpu": True,
            "prototype_ids": [item["id"] for item in TAXONOMY],
            "prototypes": prototypes,
            "ids": [str(row.get("source_document_id")) for row in posts],
            "vectors": vectors,
        }
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(stored))
    prototypes = list(zip(stored["prototype_ids"], stored["prototypes"]))
    by_id = {source_id: vector for source_id, vector in zip(stored["ids"], stored["vectors"])}
    kept = []
    rejected = Counter()
    examples = {name: [] for name in ("accepted", "rejected")}
    for row in posts:
        source_id = str(row.get("source_document_id"))
        medium = row["medium"]
        output = row.get("output") or ""
        words = content_words(output)
        if words < MIN_WORDS[medium]:
            rejected["insufficient_content"] += 1
            if len(examples["rejected"]) < 24 and rejected["insufficient_content"] <= 4:
                examples["rejected"].append({"id": source_id, "medium": medium, "reason": "insufficient_content", "words": words, "tail": " ".join(content_text(output).split()[:24])})
            continue
        scored = rank(by_id[source_id], prototypes)
        scores = {name: value for name, value in scored}
        folded = f" {content_text(output).casefold()} "
        if any(phrase in folded for phrase in PROMO):
            rejected["event_promotion"] += 1
            continue
        anchored = []
        for spec in TAXONOMY:
            if not spec["use"]:
                continue
            if any(anchor in folded for anchor in spec["anchors"]):
                anchored.append((scores[spec["id"]], spec["id"]))
        if not anchored:
            rejected["no_lexical_anchor"] += 1
            continue
        anchored.sort(reverse=True)
        top_score, top_id = anchored[0]
        second_score = anchored[1][0] if len(anchored) > 1 else top_score - 1
        margin = top_score - second_score
        if top_score < MIN_SCORE or margin < MIN_MARGIN:
            rejected["ambiguous_or_weak_topic"] += 1
            continue
        spec = BY_ID[top_id]
        ok, overlap = keep_topic(spec["label"], output, medium)
        if not ok:
            rejected[overlap] += 1
            continue
        name = "X" if medium == "x" else "LinkedIn"
        article = "an" if medium == "x" else "a"
        kept.append({
            "id": f"topic3-{source_id}",
            "medium": medium,
            "topic": spec["label"],
            "topic_id": spec["id"],
            "score": round(top_score, 4),
            "margin": round(margin, 4),
            "second_topic": BY_ID[anchored[1][1]]["label"] if len(anchored) > 1 else "",
            "overlap_class": overlap,
            "instruction": f"Write {article} {name} post in the style of Jason Lemkin about: {spec['label']}",
            "output": output,
            "group_id": row.get("group_id"),
            "source_document_id": source_id,
            "persona_row_id": row.get("id"),
            "target_origin": "authentic",
            "provenance": "nomic-embed-text cosine against taxonomy.py prototypes; canonical joint source_document_id; not a review-batch join",
        })
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept)
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw/social_topics.jsonl").write_text(payload, encoding="utf-8")
    topics = Counter(row["topic"] for row in kept)
    report = {
        "eligible_posts": dict(Counter(row["medium"] for row in posts)),
        "kept": len(kept),
        "kept_by_medium": dict(Counter(row["medium"] for row in kept)),
        "topics": dict(topics),
        "max_topic_share": round(max(topics.values()) / max(1, len(kept)), 3),
        "unique_topics": len(topics),
        "unique_source_ids": len({row["source_document_id"] for row in kept}),
        "unique_groups": len({row["group_id"] for row in kept}),
        "groups_with_multiple_posts": sum(1 for count in Counter(row["group_id"] for row in kept).values() if count > 1),
        "rejected": dict(rejected),
        "thresholds": {"min_score": MIN_SCORE, "min_margin": MIN_MARGIN, "min_words": MIN_WORDS},
        "embedding": "nomic-embed-text cpu num_gpu 0",
        "word_lengths": {
            medium: _lengths([content_words(row["output"]) for row in kept if row["medium"] == medium])
            for medium in ("x", "linkedin")
        },
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/social_topics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def _lengths(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {"n": len(ordered), "p10": ordered[len(ordered) // 10], "p50": ordered[len(ordered) // 2], "p90": ordered[int(len(ordered) * 0.9)]}


if __name__ == "__main__":
    main()
