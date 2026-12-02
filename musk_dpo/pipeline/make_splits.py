"""Task 5: frozen, leakage-safe splits, made BEFORE any generation.

* Chronological holdout: every post on or after CUTOFF goes to `chrono_test` (a "future" generalization test).
* Everything earlier is split by GROUP, not by post: near-duplicates (same letters-only text) and parts of one
  self-thread share a group, so they always land in the same split. Group -> split by a salted hash: 80/10/10.
* Checks: no group in two splits, and how many test posts share an 8-word span with a train post (reported).
* Writes split_manifest.jsonl (one row per post: id, split, group, tier, text sha256) and splits_manifest.json.

    python -I -X utf8 make_splits.py --labeled ../data/labeled_posts.jsonl --out ../data
"""
import argparse
import hashlib
import json
import pathlib
import re

CUTOFF = "2024-10-01"
SALT = "musk-dpo-v1"
LINK = re.compile(r"https?://\S+")
MENTION = re.compile(r"@\w+")


def shingles(text, n=8):
    w = re.sub(r"[^a-z0-9 ]+", " ", MENTION.sub(" ", LINK.sub(" ", text.lower()))).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lab = pathlib.Path(a.labeled)
    rows = [json.loads(l) for l in open(lab, encoding="utf-8")]
    for r in rows:
        group = r["thread_group"] and f"thread:{r['thread_group']}" or f"text:{r['dup_group']}"
        r["split_group"] = group
        if (r["created_at"] or "") >= CUTOFF:
            r["split"] = "chrono_test"
        else:
            h = int(hashlib.sha256(f"{SALT}|{group}".encode()).hexdigest(), 16) % 100
            r["split"] = "train" if h < 80 else ("val" if h < 90 else "test")
    # a group that straddles the cutoff goes entirely to chrono_test, so no text crosses
    straddle = {r["split_group"] for r in rows if r["split"] == "chrono_test"}
    moved = 0
    for r in rows:
        if r["split_group"] in straddle and r["split"] != "chrono_test":
            r["split"] = "chrono_test"; moved += 1
    by_group = {}
    for r in rows:
        by_group.setdefault(r["split_group"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_group.values()), "a group is in two splits"

    out = pathlib.Path(a.out)
    with open(out / "split_manifest.jsonl", "w", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps({"id": r["id"], "created_at": r["created_at"], "split": r["split"], "split_group": r["split_group"],
                                "tier": r["tier"], "kind": r["kind"],
                                "text_sha256": hashlib.sha256(r["text"].encode("utf-8")).hexdigest()}) + "\n")

    counts = {}
    for r in rows:
        counts.setdefault(r["split"], {}).setdefault(r["tier"], 0)
        counts[r["split"]][r["tier"]] += 1
    train_sh = set()
    for r in rows:
        if r["split"] == "train":
            train_sh |= shingles(r["text"])
    overlap = {s: sum(1 for r in rows if r["split"] == s and r["tier"] == "A_eligible" and shingles(r["text"]) & train_sh)
               for s in ("val", "test", "chrono_test")}
    man = {
        "labeled_file": lab.name, "labeled_sha256": hashlib.sha256(lab.read_bytes()).hexdigest(),
        "split_manifest_sha256": hashlib.sha256((out / "split_manifest.jsonl").read_bytes()).hexdigest(),
        "chrono_cutoff": CUTOFF, "salt": SALT, "ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
        "grouping": "near-duplicate text (letters only) and self-thread conversation; groups never cross splits",
        "groups_moved_to_chrono_because_they_straddle_the_cutoff": moved,
        "counts_by_split_and_tier": counts,
        "tierA_posts_sharing_an_8_word_span_with_train": overlap,
        "rule": "test and chrono_test are never used for generation prompts, retrieval, selection or tuning",
    }
    (out / "splits_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
