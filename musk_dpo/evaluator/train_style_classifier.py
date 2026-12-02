"""Musk evaluator, part 1: a tweet-level "does this sound like Elon Musk?" classifier (train split only).

Positives : Musk's own posts (original, thread part, quote text) from the TRAIN split, 4+ words, not the 300 pilot
            tweets (kept out so they can validate the classifier).
Negatives : other ways of writing the same kind of short post
            - Jason Lemkin's X posts (train split of Kevin's dataset): another tweeter
            - plain Llama 3.1 8B text (the 900 Colab negatives from PUK-28), cut into sentences: generic AI prose
            - the base model's own posts written from the pilot TITLES (generic AI tweets)
            The base model's posts written from the pilot BRIEFS are kept out for validation.
Views     : "style"  content words masked (function words, punctuation, numbers as #): cannot win on topic
            "all"    words and character n-grams
Validation (never used for fitting): held-out val Musk tweets vs held-out negatives (AUC), and three paired tests on
the pilot tweets: real tweet vs its neutral rewrite, real tweet vs the base model's post from the same brief.

    python -X utf8 train_style_classifier.py
"""
import hashlib
import html
import json
import pathlib
import random
import re
import statistics

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline, make_union

from textclean import clean
from textprep import mask_to_style

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = ROOT.parent
KEVIN = PROJECT / "colab_research" / "teammate_score_pack" / "experiments" / "EXP-20261003-004-relabel-continuations" / "raw"
LLM_NEG = PROJECT / "authorship_classifier" / "outputs_colab" / "llm_negatives_clean.jsonl"
OUT = HERE / "model"
SEED = 298


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def make_model(view, C):
    pre = mask_to_style if view == "style" else None
    lower = view != "style"
    feats = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True, preprocessor=pre, lowercase=lower),
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=pre, lowercase=lower, token_pattern=r"\S+"),
    )
    return make_pipeline(feats, LogisticRegression(C=C, max_iter=4000, class_weight="balanced"))


def sentences(texts, lo=4, hi=40):
    out = []
    for t in texts:
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if lo <= len(s.split()) <= hi]
    return out


def main():
    rng = random.Random(SEED)
    labeled = {r["id"]: r for r in rj(ROOT / "data" / "labeled_posts.jsonl")}
    split = {r["id"]: r["split"] for r in rj(ROOT / "data" / "split_manifest.jsonl")}
    pilot = {r["id"] for r in rj(ROOT / "data" / "pilot_input.jsonl")}

    def musk(which):
        return [clean(r["text"]) for i, r in labeled.items()
                if split[i] == which and i not in pilot and r["kind"] in ("original", "self_thread", "quote")
                and r["english_like"] and not r["link_only"] and len(clean(r["text"]).split()) >= 4]

    pos_train, pos_val = musk("train"), musk("val")

    ds, asg = rj(KEVIN / "dataset.jsonl"), [a for a in rj(KEVIN / "split_assignments.jsonl") if a.get("record_type") != "meta"]
    lem = {"train": [], "validation": []}
    for r, a in zip(ds, asg):
        t = clean(r.get("output") or "")
        if a.get("source_platform") == "x" and a.get("split") in lem and len(t.split()) >= 4:
            lem[a["split"]].append(t)
    llm = [r["text"] for r in rj(LLM_NEG)]
    rng.shuffle(llm)
    llm_train, llm_val = sentences(llm[:720]), sentences(llm[720:])
    gens = rj(ROOT / "musk_dpo_pilot" / "generations.jsonl")
    base_title = [clean(g["base_title"]) for g in gens if g.get("base_title")]
    base_brief = {g["id"]: clean(b["base"]) for g in gens for b in g["briefs"][:1] if b.get("base")}

    n_pos = len(pos_train)
    neg_train = rng.sample(lem["train"], min(len(lem["train"]), n_pos)) + rng.sample(llm_train, min(len(llm_train), n_pos // 2)) + base_title
    neg_val = rng.sample(lem["validation"], min(len(lem["validation"]), 1500)) + rng.sample(llm_val, min(len(llm_val), 750))
    X = pos_train + neg_train
    y = [1] * len(pos_train) + [0] * len(neg_train)
    Xv = pos_val + neg_val
    yv = [1] * len(pos_val) + [0] * len(neg_val)

    pairs = rj(ROOT / "pilot_out" / "dpo_pilot_brief_paraphrase.jsonl")
    real_tw = {g["id"]: clean(g["text"]) for g in gens}
    card = {"seed": SEED, "train": {"musk": len(pos_train), "lemkin_x": min(len(lem["train"]), n_pos),
                                    "plain_llm_sentences": min(len(llm_train), n_pos // 2), "base_model_title_posts": len(base_title)},
            "validation": {"musk_val_tweets": len(pos_val), "negatives": len(neg_val)}, "views": {}}
    OUT.mkdir(exist_ok=True)
    for view in ("style", "all"):
        best = None
        for C in (0.3, 1.0, 3.0):
            m = make_model(view, C).fit(X, y)
            auc = roc_auc_score(yv, m.predict_proba(Xv)[:, 1])
            if best is None or auc > best[0]:
                best = (auc, C, m)
        auc, C, m = best
        p = lambda texts: m.predict_proba([clean(t) for t in texts])[:, 1]
        pr, pn = p([x["chosen"] for x in pairs]), p([x["rejected"] for x in pairs])
        ids = [i for i in base_brief if i in real_tw]
        rb, bb = p([real_tw[i] for i in ids]), p([base_brief[i] for i in ids])
        res = {
            "C": C, "val_auc": round(auc, 4),
            "val_mean_p_musk": round(statistics.fmean(m.predict_proba(pos_val)[:, 1]), 3),
            "val_mean_p_negatives": round(statistics.fmean(m.predict_proba(neg_val)[:, 1]), 3),
            "pilot_real_vs_neutral_rewrite": {"pairs": len(pairs), "real_higher": round(sum(a > b for a, b in zip(pr, pn)) / len(pr), 3),
                                              "mean_real": round(statistics.fmean(pr), 3), "mean_rewrite": round(statistics.fmean(pn), 3)},
            "pilot_real_vs_base_model_from_brief": {"pairs": len(ids), "real_higher": round(sum(a > b for a, b in zip(rb, bb)) / len(rb), 3),
                                                    "mean_real": round(statistics.fmean(rb), 3), "mean_base": round(statistics.fmean(bb), 3)},
        }
        card["views"][view] = res
        joblib.dump(m, OUT / f"style_classifier_{view}.joblib")
        print(view, json.dumps(res))
    card["files"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(OUT.glob("*.joblib"))}
    card["cleaning"] = "v2-typography: html unescape, curly quotes/apostrophes made straight, ellipsis to ..., links removed, leading @mentions removed, whitespace collapsed, lone wrapping quote removed"
    card["limits"] = ["A proxy for style, never proof of authorship.", "Negatives are Lemkin's X posts and plain Llama text; "
                      "a different author style that is also not Musk would need its own check.",
                      "Musk posts from 2010 to Sept 2024 only (train split)."]
    (OUT / "model_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
