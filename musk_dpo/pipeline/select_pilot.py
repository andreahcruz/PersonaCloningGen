"""Task 6 (input): pick the pilot tweets from the TRAIN split only, spread over length, topic and era.

Tier A posts only (own, self-contained, no link, 6+ words, no duplicate). Stratified, seeded, reproducible.
Topic buckets are simple keyword rules, only used to spread the sample (never as labels for training).

    python -I -X utf8 select_pilot.py --labeled ../data/labeled_posts.jsonl --splits ../data/split_manifest.jsonl --n 300 --out ../data/pilot_input.jsonl
"""
import argparse
import collections
import hashlib
import html
import json
import random
import re

TOPICS = [
    ("space", r"\b(spacex|rocket|falcon|dragon|starship|mars|orbit|launch|nasa|raptor|booster|moon|satellite|starlink)\b"),
    ("tesla_cars", r"\b(tesla|model [s3xy]|cybertruck|autopilot|fsd|battery|batteries|gigafactory|giga|car|cars|ev|electric vehicle|semi|roadster|charging|supercharger)\b"),
    ("ai_tech", r"\b(ai|a\.i\.|artificial intelligence|agi|neural|grok|xai|robot|optimus|neuralink|software|computer|chip|dojo)\b"),
    ("x_media", r"\b(twitter|tweet|x\.com|𝕏|media|journalis|news|free speech|censor|platform|algorithm|bots?)\b"),
    ("politics_gov", r"\b(government|vote|election|president|trump|biden|democrat|republican|congress|doge|regulat|tax|law|immigra|policy|country|america|state)\b"),
    ("money_crypto", r"\b(bitcoin|crypto|dogecoin|doge|stock|shares|market|money|billion|million|price|\$\d)\b"),
]


def topic_of(text):
    t = text.lower()
    for name, pat in TOPICS:
        if re.search(pat, t):
            return name
    return "other"


def length_bucket(n):
    return "short_6_11" if n < 12 else ("medium_12_20" if n <= 20 else "long_21_plus")


def era(date):
    y = int((date or "0000")[:4])
    return "2010_2017" if y <= 2017 else ("2018_2021" if y <= 2021 else "2022_2024")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=298)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    split = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(a.splits, encoding="utf-8")}
    pool = [r for r in map(json.loads, open(a.labeled, encoding="utf-8"))
            if r["tier"] == "A_eligible" and split.get(r["id"]) == "train"]
    for r in pool:
        r["clean_text"] = html.unescape(r["text"]).strip()
        r["topic"], r["length_bucket"], r["era"] = topic_of(r["clean_text"]), length_bucket(r["n_words"]), era(r["created_at"])
    strata = collections.defaultdict(list)
    for r in pool:
        strata[(r["length_bucket"], r["topic"])].append(r)
    rng = random.Random(a.seed)
    for v in strata.values():
        v.sort(key=lambda r: r["id"])
        rng.shuffle(v)
    picked, keys = [], sorted(strata)
    while len(picked) < a.n and any(strata.values()):          # round-robin over strata: every length x topic cell gets a share
        for k in keys:
            if strata[k] and len(picked) < a.n:
                picked.append(strata[k].pop())
    picked.sort(key=lambda r: r["id"])
    with open(a.out, "w", encoding="utf-8") as h:
        for r in picked:
            h.write(json.dumps({"id": r["id"], "created_at": r["created_at"], "split": "train", "text": r["clean_text"],
                                "n_words": r["n_words"], "topic": r["topic"], "length_bucket": r["length_bucket"],
                                "era": r["era"], "has_number": r["has_number"], "joke_or_meme_cue": r["joke_or_meme_cue"],
                                "text_sha256": hashlib.sha256(r["text"].encode("utf-8")).hexdigest()}, ensure_ascii=False) + "\n")
    print("pool (train, tier A):", len(pool), "| picked:", len(picked))
    for f in ("length_bucket", "topic", "era"):
        print(f, dict(collections.Counter(r[f] for r in picked)))


if __name__ == "__main__":
    main()
