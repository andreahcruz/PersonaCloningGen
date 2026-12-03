"""Multitask SFT data for Musk, in the same shape as the Lemkin multitask SFT (one user turn -> the author's text).

Tasks (train split only; val/test tweets and interviews are never used):
  x_title   "Write an X post in the style of Elon Musk about: {title}"     -> his tweet      (Lemkin's X instruction)
  x_brief   the content brief that passed QA ("Write a post ... about N words.") -> his tweet  (our eval prompt format)
  interview "Answer this interview question in the style of Elon Musk: {question}" -> his spoken answer
Titles must pass the same checks as the DPO pipeline (2-12 words, no 5-word run copied from the tweet). Briefs are the
ones that passed QA in the full DPO run. Interview pairs: answer >= 8 words, question >= 3 words, train interviews only.

    python -I -X utf8 build_sft_data.py --out ../data/sft
"""
import argparse
import collections
import hashlib
import html
import json
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from qa_and_build import longest_common_run, words  # noqa: E402  same checks as the DPO pipeline

X_TITLE = "Write an X post in the style of Elon Musk about: {title}"
INTERVIEW = "Answer this interview question in the style of Elon Musk: {question}"
MAX_ANSWER_WORDS = 350                      # keep a training example inside the 512-1024 token budget


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def clean_tweet(t):
    return " ".join(html.unescape(t).split()) if "\n" not in t else "\n".join(" ".join(x.split()) for x in html.unescape(t).split("\n")).strip()


def row(rid, task, prompt, answer, meta):
    return {"id": rid, "task": task, "split": "train",
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}], "meta": meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-share", type=float, default=0.05, help="share of rows held out for eval loss (by source item)")
    ap.add_argument("--seed", type=int, default=298)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = {r["id"]: r["split"] for r in rj(ROOT / "data" / "split_manifest.jsonl")}
    gens = rj(ROOT / "musk_dpo_full" / "generations.jsonl")
    rows, dropped = [], collections.Counter()

    # x_title
    for g in gens:
        assert split.get(g["id"]) == "train", "full-run tweets must be train split"
        t = (g.get("title") or "").strip().strip('"')
        if not 2 <= len(words(t)) <= 12:
            dropped["title_length"] += 1
            continue
        if len(longest_common_run(t, g["text"])) >= 5:
            dropped["title_copies_wording"] += 1
            continue
        rows.append(row(f"x_title:{g['id']}", "x_title", X_TITLE.format(title=t), clean_tweet(g["text"]), {"tweet_id": g["id"]}))

    # x_brief: one QA-passed brief per tweet (from the accepted DPO pairs)
    seen = set()
    for f in ("dpo_pilot_brief_paraphrase.jsonl", "dpo_pilot_brief_base.jsonl"):
        for p in rj(ROOT / "full_out" / f):
            if p["id"] in seen:
                continue
            assert p["split"] == "train"
            seen.add(p["id"])
            rows.append(row(f"x_brief:{p['id']}", "x_brief", p["prompt"], clean_tweet(p["chosen"]), {"tweet_id": p["id"]}))

    # interview
    for p in rj(ROOT / "data" / "interviews" / "qa_pairs_split.jsonl"):
        if p["split"] != "train" or not p["usable"]:
            continue
        ans = p["answer"]
        if len(ans.split()) > MAX_ANSWER_WORDS:
            dropped["interview_answer_too_long"] += 1
            continue
        rows.append(row(f"interview:{p['doc_id']}:{p['idx']}", "interview", INTERVIEW.format(question=p["question"]), ans,
                        {"doc_id": p["doc_id"], "question_speaker": p["question_speaker"]}))

    # eval-loss holdout by source item (a tweet's x_title and x_brief rows stay together)
    def item(r):
        return r["meta"].get("tweet_id") or f"{r['meta']['doc_id']}:{r['id'].rsplit(':', 1)[1]}"
    items = sorted({item(r) for r in rows})
    random.Random(a.seed).shuffle(items)
    hold = set(items[: int(len(items) * a.eval_share)])
    train = [r for r in rows if item(r) not in hold]
    evl = [r for r in rows if item(r) in hold]
    random.Random(a.seed).shuffle(train)
    for name, data in (("musk_sft_train.jsonl", train), ("musk_sft_eval.jsonl", evl)):
        with open(out / name, "w", encoding="utf-8", newline="\n") as h:
            for r in data:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ("musk_sft_train.jsonl", "musk_sft_eval.jsonl")}
    by_task = lambda d: dict(collections.Counter(r["task"] for r in d))
    words_task = lambda d: {k: sum(len(r["messages"][1]["content"].split()) for r in d if r["task"] == k) for k in by_task(d)}
    card = {"train_rows": len(train), "eval_rows": len(evl), "train_by_task": by_task(train), "eval_by_task": by_task(evl),
            "train_answer_words_by_task": words_task(train), "dropped": dict(dropped), "sha256": sha,
            "instructions": {"x_title": X_TITLE, "interview": INTERVIEW, "x_brief": "QA-passed brief prompt from the DPO pipeline"},
            "sources": {"tweets": "Kaggle dadalyndell tier A train split (musk_dpo_full run)",
                        "interviews": "data/interviews/qa_pairs_split.jsonl, train documents only"}}
    (out / "sft_card.json").write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
