"""Held-out tweets that become evaluation briefs: tier A of val, test and chrono_test.

val          for development comparisons (choosing settings, checkpoints)
test         final comparison only
chrono_test  final "future posts" check only (2024-10-01 onward)
Tweets sharing an 8-word run with any train post are left out (14 found when the splits were made), so a model
cannot score well on content by remembering a near-duplicate from training.

    python -I -X utf8 make_eval_input.py
"""
import collections
import hashlib
import html
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINK = re.compile(r"https?://\S+")
MENTION = re.compile(r"@\w+")


def shingles(t, n=8):
    w = re.sub(r"[^a-z0-9 ]+", " ", MENTION.sub(" ", LINK.sub(" ", t.lower()))).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    labeled = [json.loads(l) for l in open(ROOT / "data" / "labeled_posts.jsonl", encoding="utf-8")]
    split = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(ROOT / "data" / "split_manifest.jsonl", encoding="utf-8")}
    train_sh = set()
    for r in labeled:
        if split[r["id"]] == "train":
            train_sh |= shingles(r["text"])
    rows, dropped = [], collections.Counter()
    for r in labeled:
        s = split[r["id"]]
        if s not in ("val", "test", "chrono_test") or r["tier"] != "A_eligible":
            continue
        if shingles(r["text"]) & train_sh:
            dropped[s] += 1
            continue
        rows.append({"id": r["id"], "created_at": r["created_at"], "split": s, "text": html.unescape(r["text"]).strip(),
                     "n_words": r["n_words"], "text_sha256": hashlib.sha256(r["text"].encode("utf-8")).hexdigest()})
    rows.sort(key=lambda r: (r["split"], r["id"]))
    out = ROOT / "data" / "eval_input.jsonl"
    with open(out, "w", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("eval tweets:", dict(collections.Counter(r["split"] for r in rows)), "| dropped (near-duplicate of train):", dict(dropped))
    print("sha256", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
