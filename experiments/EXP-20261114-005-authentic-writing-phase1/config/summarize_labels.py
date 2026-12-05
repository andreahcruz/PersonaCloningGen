"""Summarize the social label pilot and flag leakage risks. Does not edit labels."""
import json
import re
from collections import Counter
from pathlib import Path

OUT = Path("experiments/EXP-20261114-005-authentic-writing-phase1")
rows = [json.loads(line) for line in (OUT / "raw/pilot_review_packets.jsonl").open(encoding="utf-8") if line.strip()]
print("n", len(rows), "model", Counter(r["label_model"] for r in rows))
for medium in ("x", "linkedin"):
    group = [r for r in rows if r["format"] == medium]
    abstain = [r for r in group if r["abstain"]]
    labeled = [r for r in group if not r["abstain"]]
    print(medium, "n", len(group), "labeled", len(labeled), "abstain", len(abstain), "with_angle", sum(bool(r["angle"]) for r in labeled))
    print(" strata", Counter(r["stratum"].split("|")[0] for r in group))
    print(" promo", sum(r["promo_event"] for r in group), "ellipsis", sum(r["ellipsis_ending"] for r in group), "url", sum(r["has_url"] for r in group))

def toks(text):
    return re.findall(r"[a-z0-9']+", (text or "").casefold())

flags = []
for r in rows:
    if r["abstain"]:
        continue
    body = set(toks(r["body"]))
    topic = toks(r["topic"] or "")
    overlap = [t for t in topic if t in body and t not in {"a", "an", "the", "of", "to", "and", "for", "in", "on", "how", "why", "what", "when", "with"}]
    numbers = re.findall(r"\d[\d,]*%?", r["topic"] or "")
    body_numbers = set(re.findall(r"\d[\d,]*%?", r["body"]))
    leaked_numbers = [n for n in numbers if n in body_numbers]
    angle = r["angle"] or ""
    if len(topic) > 18 or len(toks(angle)) > 28 or leaked_numbers or len(overlap) >= max(6, int(0.8 * len(topic))):
        flags.append({
            "id": r["pilot_id"],
            "topic_words": len(topic),
            "angle_words": len(toks(angle)),
            "content_overlap": len(overlap),
            "leaked_numbers": leaked_numbers,
            "topic": r["topic"],
            "angle": r["angle"],
        })
print("risk_flags", len(flags))
for item in flags[:40]:
    print(item["id"], item["topic_words"], item["angle_words"], item["content_overlap"], item["leaked_numbers"], "|", item["topic"])
