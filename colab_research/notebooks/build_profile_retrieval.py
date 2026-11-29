"""Phase 2 foundation for PerFine and LOGIC (laptop, CPU only): a train-only retrieval index over Lemkin's blogs.

PerFine (Maram et al., AACL 2026): the author's profile = top-k entries retrieved with Contriever (paper: top-k 4). Query = the
request itself (query function is the identity). The paper's email experiment drops the neighbour profiles; so do we.
LOGIC (Liu et al., Findings EMNLP 2025): retrieves OUTLINES of related entities (Wikipedia in the paper). Here: the heading
outlines of the most similar train blogs (78% of train blogs have >= 3 heading-like lines).

Both read from the same ranking, computed once for the 12 validation panel titles. Only the 1,829 train-owned blogs are indexed;
validation and test blogs are never read, and the panel titles' own articles are not in the index.

    python -X utf8 build_profile_retrieval.py
Output: ../UPLOAD_TO_DRIVE/data/retrieval_panel.json
"""
import argparse
import hashlib
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(HERE))
from trim_footers import trim

MODEL_ID = "facebook/contriever"
TOP_SAVED = 8


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def headings(text):
    """Heading-like lines: 2-12 words, capitalised, no sentence-final period, not a link or a trailing comma."""
    out = []
    for line in text.split("\n"):
        s = line.strip()
        w = len(s.split())
        if 2 <= w <= 12 and s[0].isupper() and not re.search(r'[.!]["”’)]?$', s) and not s.endswith(",") \
                and not s.startswith(("http", "pic.")):
            out.append(s.rstrip(":"))
    return out


def mean_pool(model, tok, texts, device, max_len, batch=16):
    import torch
    vecs = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.no_grad():
            hid = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hid.dtype)
        vecs.append(((hid * mask).sum(1) / mask.sum(1)).cpu().numpy())
        if (i // batch) % 20 == 0:
            print(f"  encoded {min(i + batch, len(texts))}/{len(texts)}", flush=True)
    return np.concatenate(vecs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blogs", default=str(PKG / "UPLOAD_TO_DRIVE/data/jasonlemkin_blog_cleaned.jsonl"))
    ap.add_argument("--train", default=str(PKG / "teammate_score_pack/experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl"))
    ap.add_argument("--panel", default=str(PKG / "UPLOAD_TO_DRIVE/data/FROZEN_DIAGNOSTIC_PANEL.jsonl"))
    ap.add_argument("--out", default=str(PKG / "UPLOAD_TO_DRIVE/data/retrieval_panel.json"))
    ap.add_argument("--cache", default=str(PKG / "results/retrieval"))
    args = ap.parse_args()
    cache = pathlib.Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    blogs = read_jsonl(args.blogs)
    train = read_jsonl(args.train)
    panel = read_jsonl(args.panel)
    assert all(r["split"] == "train" for r in train) and all(p["split"] == "validation" for p in panel)
    ids = [r["id"] for r in train]
    assert not ({p["id"] for p in panel} & set(ids)), "a panel article is in the train index"
    texts = [trim(blogs[int(r["id"].split(":")[1]) - 1]["content"]) for r in train]
    print(f"train-owned blogs: {len(ids)} | panel titles: {len(panel)}")

    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).eval()
    f = cache / "contriever_train.npy"
    if f.is_file() and np.load(f).shape[0] == len(ids):
        D = np.load(f)
    else:
        D = mean_pool(model, tok, texts, "cpu", 512)
        np.save(f, D)
    Q = mean_pool(model, tok, [p["title"] for p in panel], "cpu", 64)
    sims = Q @ D.T                                  # Contriever is trained for dot-product similarity

    out_rows = []
    for qi, p in enumerate(panel):
        order = np.argsort(-sims[qi])[:TOP_SAVED]
        items = []
        for rank, j in enumerate(order, 1):
            h = headings(texts[j])
            items.append({"rank": rank, "id": ids[j], "title": train[j]["title"], "score": round(float(sims[qi, j]), 4),
                          "words": len(texts[j].split()), "outline": h[:14], "text": texts[j]})
        out_rows.append({"panel_id": p["id"], "title": p["title"], "query": p["title"], "retrieved": items})
        print(p["id"], "|", p["title"][:60], "->", [(i["id"], i["score"]) for i in items[:4]])

    out = {
        "method": "Contriever dense retrieval over train-owned Lemkin blogs (PerFine profile) + heading outlines (LOGIC)",
        "retriever": {"model_id": MODEL_ID, "pooling": "mean", "max_len": 512, "similarity": "dot product",
                      "paper_setting": "Contriever, top-k 4 (PerFine, Sec. 4)"},
        "index": "1,829 train-owned blogs (included_train.jsonl), footer-scrubbed; validation and test blogs never read",
        "queries": "the panel title (query function = identity, as in PerFine)",
        "outline_rule": "heading-like lines: 2-12 words, capitalised, no final period (first 14 kept)",
        "panel": out_rows,
    }
    pathlib.Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", args.out, "sha256", hashlib.sha256(pathlib.Path(args.out).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
