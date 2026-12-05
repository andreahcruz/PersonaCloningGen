"""Replay the joint schedule and the social-topic filter. Does not train."""
from __future__ import annotations

import json
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261201-006-targeted-joint"
SOCIAL = ROOT / "experiments/EXP-20261115-007-automated-topic-repair/raw/batch_outcomes.jsonl"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import keep_topic, old_reveals, overlap_class, words  # noqa: E402


def schedule(rows: list[dict], steps: int, seed: int) -> list[dict]:
    rng = random.Random(seed)

    def pool(predicate):
        found = [row for row in rows if predicate(row)]
        if not found:
            raise SystemExit("empty training pool")
        return found

    long = pool(lambda row: row["kind"] == "persona" and row["medium"] in {"blog", "dear_saastr", "qa", "continuation"})
    opening = pool(lambda row: row["kind"] == "persona" and row["medium"] == "opening")
    short = pool(lambda row: row["kind"] == "persona" and row["medium"] in {"x", "linkedin"})
    guided = pool(lambda row: row["kind"] == "guided")
    style = pool(lambda row: row["kind"] == "style")
    realize = pool(lambda row: row["kind"] == "realization")
    topic = [row for row in rows if row["kind"] == "topic"]
    counter = [row for row in rows if row["kind"] == "counterfactual"]
    capability = pool(lambda row: row["kind"] == "capability")
    order = []
    for step in range(steps):
        order.append(rng.choice(long))
        order.append(rng.choice(opening if rng.random() < 0.25 else long))
        roll = rng.random()
        order.append(rng.choice(realize if roll < 0.60 else guided if roll < 0.80 else style))
        phase = step % 8
        if phase == 7:
            order.append(rng.choice(capability))
        elif phase == 3 and counter:
            order.append(rng.choice(counter))
        elif phase % 2 == 0 and topic:
            order.append(rng.choice(topic))
        else:
            order.append(rng.choice(short))
    return order


def window(order: list[dict], start: int, stop: int) -> dict:
    chunk = order[start * 4:stop * 4]
    kinds = Counter(row["kind"] for row in chunk)
    media = Counter(row.get("medium") for row in chunk)
    tokens = Counter()
    for row in chunk:
        tokens[row["kind"]] += int(row["supervised"])
    return {
        "steps": [start, stop],
        "visits": len(chunk),
        "unique_ids": len({row["id"] for row in chunk}),
        "kinds": dict(kinds),
        "media": dict(media),
        "supervised_tokens": dict(tokens),
    }


def exposure() -> dict:
    packed = pickle.loads((PRIOR / "metrics/packed_2048.pkl").read_bytes())
    rows = [
        {
            "id": row["id"], "kind": row["kind"], "medium": row.get("medium"),
            "supervised": int(row["supervised"]), "tokens": int(row["tokens"]),
        }
        for row in packed
    ]
    order = schedule(rows, 180, 29868)
    kinds = Counter(row["kind"] for row in order)
    expected = {"persona": 405, "guided": 40, "topic": 90, "style": 34, "realization": 106, "counterfactual": 23, "capability": 22}
    if dict(kinds) != expected:
        raise SystemExit(f"schedule replay mismatch: {dict(kinds)}")
    counts = Counter(row["id"] for row in order)
    topic_rows = [row for row in rows if row["kind"] == "topic"]
    topic_visits = Counter(row["id"] for row in order if row["kind"] == "topic")
    by_medium = Counter(row["medium"] for row in topic_rows)
    visited_medium = Counter()
    for row in topic_rows:
        if topic_visits[row["id"]]:
            visited_medium[row["medium"]] += 1
    lengths = sorted(row["tokens"] for row in order)
    def pick(fraction: float) -> int:
        return lengths[round(fraction * (len(lengths) - 1))]
    return {
        "inventory_rows": len(rows),
        "visits": len(order),
        "unique_visited": len(counts),
        "repeated_ids": sum(1 for count in counts.values() if count > 1),
        "max_repeats": max(counts.values()),
        "kinds": dict(kinds),
        "kind_match": True,
        "style_visits": kinds["style"],
        "media": dict(Counter(row["medium"] for row in order)),
        "supervised_tokens": {kind: sum(row["supervised"] for row in order if row["kind"] == kind) for kind in kinds},
        "sequence_tokens": {"min": lengths[0], "p50": pick(0.5), "p90": pick(0.9), "max": lengths[-1]},
        "topic_inventory_by_medium": dict(by_medium),
        "topic_rows_visited_by_medium": dict(visited_medium),
        "topic_x_visits": sum(topic_visits[row["id"]] for row in topic_rows if row["medium"] == "x"),
        "topic_x_ids": [row["id"] for row in topic_rows if row["medium"] == "x"],
        "windows": {
            "through_60": window(order, 0, 60),
            "through_120": window(order, 0, 120),
            "through_180": window(order, 0, 180),
            "after_120": window(order, 120, 180),
        },
    }


def snippet(text: str) -> str:
    return " ".join((text or "").split())[:180]


def topics(posts: dict[str, dict]) -> dict:
    funnel = Counter()
    classes = Counter()
    decisions = Counter()
    examples = []
    matched = Counter()
    for line in SOCIAL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        platform = row.get("platform")
        funnel[f"all:{platform}"] += 1
        decisions[f"{platform}:{row.get('final_decision')}"] += 1
        if row.get("final_decision") != "AUTO_ACCEPT" or not row.get("final_topic"):
            continue
        funnel[f"accept:{platform}"] += 1
        if row.get("repair_count") == 0 and row.get("final_topic") == row.get("original_topic"):
            funnel[f"old_label_gate:{platform}"] += 1
        topic = " ".join(str(row.get("final_topic") or "").split())
        if not 2 <= len(words(topic)) <= 16:
            funnel[f"length_reject:{platform}"] += 1
            continue
        post = posts.get(str(row.get("source_document_id")))
        if post is None or post["medium"] != platform:
            funnel[f"not_in_joint_persona:{platform}"] += 1
            continue
        matched[platform] += 1
        old = old_reveals(topic, post["output"])
        if old:
            funnel[f"old_reveals_reject:{platform}"] += 1
        kept, label = keep_topic(topic, post["output"], platform)
        classes[f"{platform}:{label}"] += 1
        if kept:
            funnel[f"new_keep:{platform}"] += 1
        else:
            funnel[f"new_reject:{platform}"] += 1
        if len(examples) < 16 and (old or not kept):
            examples.append({
                "platform": platform,
                "source_document_id": row.get("source_document_id"),
                "topic": topic,
                "old_rejected": old,
                "new_label": label,
                "new_kept": kept,
                "repair_count": row.get("repair_count"),
                "snippet": snippet(post["output"]),
            })
    return {"funnel": dict(funnel), "classes": dict(classes), "decisions": dict(decisions), "matched": dict(matched), "examples": examples}


def main() -> None:
    posts = {}
    persona_media = Counter()
    for line in (PRIOR / "raw/joint.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") != "persona":
            continue
        persona_media[row.get("medium")] += 1
        if row.get("medium") in {"x", "linkedin"}:
            posts[str(row.get("source_document_id"))] = row
    report = {"exposure": exposure(), "persona_media": dict(persona_media), "topics": topics(posts)}
    destination = EXP / "metrics/audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "style_visits": report["exposure"]["style_visits"],
        "topic_x_visits": report["exposure"]["topic_x_visits"],
        "unique_visited": report["exposure"]["unique_visited"],
        "funnel": report["topics"]["funnel"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
