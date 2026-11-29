"""ZeroStylus (adapted) step 1, laptop CPU only: build the template repositories and match every source sentence/paragraph.

Follows Wu and Deng, "Long Text Style Transfer via a Dual-Layered Template Framework" (ZeroStylus), Phase 1 and the matching
half of Phase 2:
  * sentence repository  = DBSCAN clusters of sentence embeddings; each cluster is represented by the REAL train sentence
                           closest to the cluster centroid (the paper's "prototypical sentence template")
  * paragraph repository = paragraph embeddings (mean of their sentence embeddings); a paragraph becomes a template only if
                           it is farther than epsilon from every template already stored (the paper's threshold rule)
  * matching             = each source sentence -> closest sentence template (cosine); each source paragraph -> closest
                           paragraph template (Euclidean on the normalised vectors)
Adapted, not the paper's setup: the encoder is the Wegmann et al. style encoder (the paper used GPT-4o / DeepSeek-R1 as the
encoder), the style corpus is Kevin's 1,829 train-owned Lemkin blogs, the source text is a checkpoint-250 draft, and the paper
publishes no prompt strings, so the prompts in notebook 03 are ours. Validation and test blogs are never read.

    python -X utf8 build_zerostylus.py
Output: ../UPLOAD_TO_DRIVE/data/zerostylus_jobs.json (templates actually used + one entry per source paragraph)
"""
import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(HERE))
from trim_footers import trim

MODEL_ID = "AnnaWegmann/Style-Embedding"
MODEL_REVISION = "d7d0f5ca829316a8f5695e49dfce80b86db5e76c"
SEED = 0
N_PARAGRAPHS = 5000           # sampled train paragraphs (their sentences also form the sentence pool)
SENT_WORDS = (8, 40)
PARA_WORDS = (25, 180)
PASS_THROUGH_WORDS = 8        # source paragraphs shorter than this (headings, one-liners) are kept unchanged

_SPLIT = re.compile(r'(?<=[.!?])["”’)]*\s+(?=["“(]?[A-Z0-9])')
_ABBREV = ("U.S.", "U.K.", "Mr.", "Mrs.", "Ms.", "Dr.", "Inc.", "vs.", "e.g.", "i.e.", "etc.", "St.", "No.")


def split_sentences(text):
    text = " ".join(text.split())
    if not text:
        return []
    parts, buf = [], ""
    for piece in _SPLIT.split(text):
        buf = (buf + " " + piece).strip() if buf else piece
        if buf.endswith(_ABBREV):
            continue
        parts.append(buf)
        buf = ""
    if buf:
        parts.append(buf)
    return parts


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normed(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blogs", default=str(PKG / "UPLOAD_TO_DRIVE/data/jasonlemkin_blog_cleaned.jsonl"))
    ap.add_argument("--train", default=str(PKG / "teammate_score_pack/experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl"))
    ap.add_argument("--source", default=str(PKG / "results/checkpoint250_trimmed/drafts.jsonl"),
                    help="drafts to rewrite (the footer-trimmed checkpoint-250 control)")
    ap.add_argument("--out", default=str(PKG / "UPLOAD_TO_DRIVE/data/zerostylus_jobs.json"))
    ap.add_argument("--cache", default=str(PKG / "results/zerostylus"))
    ap.add_argument("--n-sent-templates", type=int, default=120, help="target size of the sentence repository")
    ap.add_argument("--n-para-templates", type=int, default=120, help="target size of the paragraph repository")
    args = ap.parse_args()
    cache = pathlib.Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    blogs = read_jsonl(args.blogs)
    train = read_jsonl(args.train)
    assert all(r["split"] == "train" for r in train)
    rng = random.Random(SEED)

    # ---- style corpus: train paragraphs that look like prose ----
    paras = []
    for r in train:
        body = trim(blogs[int(r["id"].split(":")[1]) - 1]["content"])
        for p in body.split("\n"):
            p = p.strip()
            w = len(p.split())
            if PARA_WORDS[0] <= w <= PARA_WORDS[1] and "http" not in p and "pic.twitter" not in p:
                sents = split_sentences(p)
                if len(sents) >= 2:
                    paras.append({"blog": r["id"], "text": " ".join(sents), "sents": sents})
    print("candidate train paragraphs:", len(paras))
    rng.shuffle(paras)
    paras = paras[:N_PARAGRAPHS]
    sent_texts, sent_para = [], []
    for pi, p in enumerate(paras):
        for s in p["sents"]:
            sent_texts.append(s)
            sent_para.append(pi)
    print("sampled paragraphs:", len(paras), "| sentences:", len(sent_texts))

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device="cpu")
    model.max_seq_length = 128

    def encode(texts, name):
        f = cache / f"{name}.npy"
        if f.is_file():
            arr = np.load(f)
            if arr.shape[0] == len(texts):
                return arr
        started = time.time()
        arr = model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
        np.save(f, arr)
        print(f"encoded {len(texts)} {name} in {time.time() - started:.0f} s", flush=True)
        return arr

    E = normed(encode(sent_texts, "train_sentences"))
    sent_para = np.array(sent_para)
    P = normed(np.stack([E[sent_para == pi].mean(axis=0) for pi in range(len(paras))]))   # paragraph vector = mean of its sentences

    # ---- sentence repository: DBSCAN, representative = real sentence nearest the centroid ----
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors
    ok = np.array([SENT_WORDS[0] <= len(s.split()) <= SENT_WORDS[1] for s in sent_texts])
    pool = np.where(ok)[0]
    if len(pool) > 15000:
        pool = np.array(sorted(rng.sample(list(pool), 15000)))
    from sklearn.decomposition import PCA
    pca = PCA(16, random_state=SEED).fit(E[pool])      # DBSCAN chains into one giant cluster in 768 dimensions; 16 gives clean clusters
    X = normed(pca.transform(E[pool]))
    min_samples = 10
    nn = NearestNeighbors(n_neighbors=min_samples, metric="euclidean").fit(X)
    kd = np.sort(nn.kneighbors(X)[0][:, -1])
    best = None
    for q in (0.05, 0.1, 0.15, 0.2, 0.3):
        eps = float(np.quantile(kd, q))
        lab = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean", n_jobs=-1).fit_predict(X)
        n = int(lab.max() + 1)
        noise = float((lab < 0).mean())
        sizes = np.bincount(lab[lab >= 0]) if n else np.array([0])
        giant = float(sizes.max() / max(1, (lab >= 0).sum()))          # share of clustered sentences in the biggest cluster
        print(f"  DBSCAN quantile {q}: eps {eps:.3f} -> {n} clusters, noise {noise:.2f}, biggest cluster {int(sizes.max())} ({giant:.0%})", flush=True)
        if n >= 20 and giant <= 0.45 and (best is None or abs(n - args.n_sent_templates) < abs(best[1] - args.n_sent_templates)):
            best = (eps, n, noise, lab)
    assert best is not None, "DBSCAN found no usable clustering; widen the eps search"
    eps_s, n_clusters, noise, lab = best
    print(f"chosen eps {eps_s:.3f}: {n_clusters} clusters, noise {noise:.2f}")
    sent_templates = []
    for c in range(n_clusters):
        members = np.where(lab == c)[0]
        centroid = X[members].mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-12
        rep = members[int(np.argmax(X[members] @ centroid))]
        sent_templates.append({"cluster": c, "size": int(len(members)), "text": sent_texts[pool[rep]],
                               "blog": paras[sent_para[pool[rep]]]["blog"], "vec": centroid})
    ST = np.stack([t["vec"] for t in sent_templates])

    # ---- paragraph repository: threshold-controlled incremental adds ----
    def build_repo(eps):
        repo = []
        for i in range(len(P)):
            if not repo or np.min(np.linalg.norm(P[repo] - P[i], axis=1)) > eps:
                repo.append(i)
        return repo

    lo, hi = 0.0, 2.0
    for _ in range(14):                                   # find epsilon that gives about n_para_templates templates
        mid = (lo + hi) / 2
        if len(build_repo(mid)) > args.n_para_templates:
            lo = mid
        else:
            hi = mid
    eps_p = hi
    repo = build_repo(eps_p)
    print(f"paragraph repository: eps {eps_p:.3f} -> {len(repo)} templates")
    para_templates = [{"template": k, "blog": paras[i]["blog"], "text": paras[i]["text"],
                       "sentences": len(paras[i]["sents"]), "words": len(paras[i]["text"].split())}
                      for k, i in enumerate(repo)]
    PT = P[repo]

    # ---- source drafts: match each sentence and each paragraph ----
    src = read_jsonl(args.source)
    jobs = []
    all_sents, index = [], []
    for d, row in enumerate(src):
        for pi, para in enumerate(row["text"].split("\n")):
            para = para.strip()
            if not para:
                continue
            sents = split_sentences(para)
            rewrite = len(para.split()) >= PASS_THROUGH_WORDS and para[-1] in '.!?"”’)'
            jobs.append({"draft_id": row["id"], "para_index": pi, "text": para, "sentences": sents, "rewrite": rewrite})
            if rewrite:
                for si, s in enumerate(sents):
                    all_sents.append(s)
                    index.append((len(jobs) - 1, si))
    SE = normed(model.encode(all_sents, batch_size=64, show_progress_bar=False, convert_to_numpy=True))
    SEp = normed(pca.transform(SE))
    best_t = np.argmax(SEp @ ST.T, axis=1)
    sims = (SEp @ ST.T)[np.arange(len(SEp)), best_t]
    for (ji, si), t, sm in zip(index, best_t, sims):
        job = jobs[ji]
        job.setdefault("sentence_templates", [None] * len(job["sentences"]))
        job["sentence_templates"][si] = {"cluster": int(t), "cosine": round(float(sm), 4)}
    for ji, job in enumerate(jobs):
        if job["rewrite"]:
            pe = normed(np.stack([SE[[k for k, (j, _) in enumerate(index) if j == ji]].mean(axis=0)]))
            d = np.linalg.norm(PT - pe[0], axis=1)
            job["paragraph_template"] = int(np.argmin(d))
            job["paragraph_distance"] = round(float(d.min()), 4)
    print("source paragraphs:", len(jobs), "| to rewrite:", sum(j["rewrite"] for j in jobs), "| sentences:", len(all_sents))

    used_s = sorted({st["cluster"] for j in jobs for st in j.get("sentence_templates", []) if st})
    used_p = sorted({j["paragraph_template"] for j in jobs if j["rewrite"]})
    out = {
        "method": "ZeroStylus (adapted): sentence + paragraph template repositories built from train blogs",
        "paper": "Wu and Deng, Long Text Style Transfer via a Dual-Layered Template Framework (ZeroStylus)",
        "encoder": {"model_id": MODEL_ID, "revision": MODEL_REVISION, "role": "sentence/paragraph embeddings"},
        "style_corpus": "Kevin's 1,829 train-owned blogs (included_train.jsonl), footer-scrubbed; 5,000 sampled paragraphs",
        "source_drafts": str(pathlib.Path(args.source).relative_to(PKG)),
        "params": {"seed": SEED, "dbscan_eps": round(eps_s, 4), "dbscan_min_samples": min_samples, "pca_dims_before_dbscan": 16,
                   "sentence_clusters": n_clusters, "noise_fraction": round(noise, 3), "dbscan_pool": int(len(pool)),
                   "paragraph_epsilon": round(eps_p, 4), "paragraph_templates": len(repo),
                   "pass_through_words": PASS_THROUGH_WORDS},
        "dbscan_note": "On the raw 768-d style vectors DBSCAN chained about 75% of clustered sentences into one cluster, so the vectors are reduced to 16 PCA dimensions first (an adaptation). About 70% of sentences are noise: the repository covers recurring sentence families, not every sentence.",
        "sentence_templates": {str(t["cluster"]): {"text": t["text"], "blog": t["blog"], "cluster_size": t["size"]}
                               for t in sent_templates if t["cluster"] in set(used_s)},
        "paragraph_templates": {str(t["template"]): t for t in para_templates if t["template"] in set(used_p)},
        "source_meta": {r["id"]: {"panel_id": r["panel_id"], "group_id": r["group_id"], "title": r["title"],
                                  "seed": r["seed"], "source_words": r["words"]} for r in src},
        "jobs": jobs,
        "notes": ["The paper publishes no prompt strings; the prompts in notebook 03 are ours.",
                  "Templates are real train sentences/paragraphs; the repository was built without any validation text."],
    }
    pathlib.Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", args.out, "sha256", hashlib.sha256(pathlib.Path(args.out).read_bytes()).hexdigest())
    print("sentence templates used:", len(used_s), "| paragraph templates used:", len(used_p))


if __name__ == "__main__":
    main()
