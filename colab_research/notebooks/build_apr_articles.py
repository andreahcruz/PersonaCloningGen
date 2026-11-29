"""APR pilot step 1 (laptop, no model): pick the train-owned articles that notebook 04 will paraphrase.

APR (CharacterBot / Beyond Profile) paraphrases first-person essays into third-person text with explicit attribution. Kevin's
notes: use train-owned articles only, never validation or test blogs, and review attribution by hand. This script samples N
articles from the 1,829 train-owned blogs (footer-scrubbed), 250-900 words, with a quota of quote-heavy articles because
those are where a guest's claim is most likely to be moved onto Lemkin.

    python -X utf8 build_apr_articles.py [--n 30]
Output: ../UPLOAD_TO_DRIVE/data/apr_articles.json
"""
import argparse
import hashlib
import json
import pathlib
import random
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PKG / "teammate_score_pack/experiments/EXP-20261122-006-apr-pilot/config"))
from trim_footers import trim
from apr_prompt import APR_PROMPT  # Kevin's transcribed CharacterBot Table 14 prompt, English-adapted

SEED = 0
WORDS = (250, 900)
CUES = re.compile(r"(?i)\b(said|says|told|according to|explained|added|noted)\b")


def quote_heavy(text):
    return len(re.findall(r"[“\"]", text)) >= 2 and len(CUES.findall(text)) >= 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--quota", type=int, default=10, help="how many of the N must be quote-heavy")
    ap.add_argument("--blogs", default=str(PKG / "UPLOAD_TO_DRIVE/data/jasonlemkin_blog_cleaned.jsonl"))
    ap.add_argument("--train", default=str(PKG / "teammate_score_pack/experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl"))
    ap.add_argument("--out", default=str(PKG / "UPLOAD_TO_DRIVE/data/apr_articles.json"))
    args = ap.parse_args()

    blogs = [json.loads(l) for l in open(args.blogs, encoding="utf-8") if l.strip()]
    train = [json.loads(l) for l in open(args.train, encoding="utf-8") if l.strip()]
    assert all(r["split"] == "train" for r in train)
    pool = []
    for r in train:
        text = trim(blogs[int(r["id"].split(":")[1]) - 1]["content"])
        w = len(text.split())
        if WORDS[0] <= w <= WORDS[1] and "http" not in text:
            pool.append({"id": r["id"], "group_id": r["group_id"], "stratum": r["stratum"], "title": r["title"],
                         "words": w, "quote_heavy": quote_heavy(text), "article": text})
    rng = random.Random(SEED)
    heavy = [p for p in pool if p["quote_heavy"]]
    other = [p for p in pool if not p["quote_heavy"]]
    print(f"pool {len(pool)} articles | quote-heavy {len(heavy)}")
    chosen = rng.sample(heavy, min(args.quota, len(heavy))) + rng.sample(other, args.n - min(args.quota, len(heavy)))
    chosen.sort(key=lambda p: p["id"])
    out = {
        "method": "APR (authorial perspective reframing), paraphrase-only pilot",
        "paper": "CharacterBot / Beyond Profile, Table 14 (English-adapted prompt in EXP-20261122-006 apr_prompt.py)",
        "prompt": APR_PROMPT, "prompt_sha256": hashlib.sha256(APR_PROMPT.encode("utf-8")).hexdigest(),
        "selection": {"seed": SEED, "words": list(WORDS), "n": len(chosen), "quote_heavy_quota": args.quota,
                      "source": "included_train.jsonl (train-owned only; validation and test blogs never read)"},
        "articles": chosen,
    }
    pathlib.Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", args.out, "sha256", hashlib.sha256(pathlib.Path(args.out).read_bytes()).hexdigest())
    print("articles:", len(chosen), "| quote-heavy:", sum(p["quote_heavy"] for p in chosen), "| median words:",
          sorted(p["words"] for p in chosen)[len(chosen) // 2], "| strata:",
          {s: sum(p["stratum"] == s for p in chosen) for s in {p["stratum"] for p in chosen}})


if __name__ == "__main__":
    main()
