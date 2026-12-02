"""Version-proof copy of the Musk style classifier and of the train-copy index, so Colab (newer scikit-learn) and the
laptop give the same scores.

A pickled scikit-learn model only loads reliably in the version that saved it. This file exports what the model
learned (vocabularies, idf weights, logistic-regression weights, analyzer settings) to plain JSON/NumPy and scores
with the same arithmetic: term counts -> sublinear tf (1 + log) -> x idf -> L2 norm per feature block -> blocks
concatenated -> w.x + b -> sigmoid. Only the tokenizer comes from scikit-learn (build_analyzer), which is stable.

    python -X utf8 portable_classifier.py export     # writes model/portable_{style,all}.npz and model/train_copy_index.npz
    python -X utf8 portable_classifier.py check      # proves portable == pickled on held-out texts
"""
import hashlib
import html
import json
import math
import pathlib
import sys

import numpy as np

from textprep import mask_to_style

HERE = pathlib.Path(__file__).resolve().parent
MODEL = HERE / "model"
PARAM_KEYS = ("analyzer", "ngram_range", "min_df", "sublinear_tf", "lowercase", "token_pattern")


def _analyzer(params, view):
    from sklearn.feature_extraction.text import TfidfVectorizer
    kw = {k: params[k] for k in PARAM_KEYS if k in params}
    kw["ngram_range"] = tuple(kw["ngram_range"])
    if view == "style":
        kw["preprocessor"] = mask_to_style
    return TfidfVectorizer(**kw).build_analyzer()


class PortableClassifier:
    def __init__(self, view, path=None):
        z = np.load(path or MODEL / f"portable_{view}.npz", allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        self.view, self.blocks = view, []
        offset = 0
        for i, b in enumerate(meta["blocks"]):
            vocab = json.loads(str(z[f"vocab_{i}"]))
            idf = z[f"idf_{i}"]
            self.blocks.append({"an": _analyzer(b["params"], view), "vocab": vocab, "idf": idf, "offset": offset,
                                "sublinear": b["params"]["sublinear_tf"]})
            offset += len(vocab)
        self.coef, self.intercept = z["coef"], float(z["intercept"])

    def decision(self, text):
        s = self.intercept
        for b in self.blocks:
            counts = {}
            for tok in b["an"](text):
                j = b["vocab"].get(tok)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            if not counts:
                continue
            w = {j: ((1 + math.log(c)) if b["sublinear"] else c) * float(b["idf"][j]) for j, c in counts.items()}
            norm = math.sqrt(sum(v * v for v in w.values())) or 1.0
            s += sum(v / norm * float(self.coef[b["offset"] + j]) for j, v in w.items())
        return s

    def predict_proba(self, texts):
        p = np.array([1 / (1 + math.exp(-self.decision(t))) for t in texts])
        return np.stack([1 - p, p], axis=1)


def _h(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


class CopyIndex:
    """Hashed 8-word runs and whole-tweet word strings of every TRAIN-split Musk post (no tweet text is stored)."""

    def __init__(self, path=None):
        z = np.load(path or MODEL / "train_copy_index.npz")
        self.grams, self.exact = set(z["grams"].tolist()), set(z["exact"].tolist())

    def copies(self, gram_strings, exact_string):
        return any(_h(g) in self.grams for g in gram_strings) or (exact_string and _h(exact_string) in self.exact)


def export():
    import joblib
    for view in ("style", "all"):
        pipe = joblib.load(MODEL / f"style_classifier_{view}.joblib")
        union, lr = pipe.steps[0][1], pipe.steps[1][1]
        arrays, meta = {}, {"view": view, "blocks": []}
        for i, (_, vec) in enumerate(union.transformer_list):
            params = {k: getattr(vec, k) for k in PARAM_KEYS}
            meta["blocks"].append({"params": params})
            arrays[f"vocab_{i}"] = np.array(json.dumps({k: int(v) for k, v in vec.vocabulary_.items()}, ensure_ascii=False))
            arrays[f"idf_{i}"] = vec.idf_.astype(np.float64)
        arrays["coef"] = lr.coef_[0].astype(np.float64)
        arrays["intercept"] = np.array(float(lr.intercept_[0]))
        arrays["meta"] = np.array(json.dumps(meta))
        np.savez_compressed(MODEL / f"portable_{view}.npz", **arrays)
    sys.path.insert(0, str(HERE))
    from musk_eval import grams, words
    root = HERE.parent
    split = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(root / "data" / "split_manifest.jsonl", encoding="utf-8")}
    g, e = set(), set()
    for line in open(root / "data" / "labeled_posts.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if split[r["id"]] != "train":
            continue
        t = html.unescape(r["text"])
        g |= {_h(x) for x in grams(t)}
        if len(words(t)) >= 3:
            e.add(_h(" ".join(words(t))))
    np.savez_compressed(MODEL / "train_copy_index.npz", grams=np.array(sorted(g), dtype=np.int64), exact=np.array(sorted(e), dtype=np.int64))
    print("exported portable classifiers and copy index:", len(g), "8-word runs,", len(e), "whole tweets")


def check():
    import joblib
    from textclean import clean
    root = HERE.parent
    texts = [clean(json.loads(l)["chosen"]) for l in open(root / "pilot_out" / "dpo_pilot_brief_paraphrase.jsonl", encoding="utf-8")]
    texts += [clean(json.loads(l)["rejected"]) for l in open(root / "pilot_out" / "dpo_pilot_brief_paraphrase.jsonl", encoding="utf-8")]
    texts += ["", "lol", "🚀🚀🚀", "Starship launch tomorrow!!"]
    for view in ("style", "all"):
        a = joblib.load(MODEL / f"style_classifier_{view}.joblib").predict_proba(texts)[:, 1]
        b = PortableClassifier(view).predict_proba(texts)[:, 1]
        print(view, "texts", len(texts), "max abs difference", float(np.max(np.abs(a - b))))
        assert np.max(np.abs(a - b)) < 1e-9, view


if __name__ == "__main__":
    {"export": export, "check": check}[sys.argv[1]]()
