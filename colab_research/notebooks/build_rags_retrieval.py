"""RAGs-to-Style step 1 (laptop, CPU only): rank Kevin's train-owned blogs by cosine similarity to the MEAN Wegmann
style embedding, and save the top documents as style examples for notebook 02.

Follows the RAGs to Style paper (PERSONALIZE 2024): embed every document with the Wegmann et al. (2022) style model,
average the vectors into one author vector, rank documents by cosine to that average, take the top k.
Adapted, not the full paper: no Flan-T5 training, the encoder sees the first 512 tokens of each (footer-scrubbed)
blog, and the 1,829 train-owned blogs of Kevin's frozen split are the profile. Validation and test blogs are never read.

    python -X utf8 build_rags_retrieval.py
Output: ../UPLOAD_TO_DRIVE/data/rags_retrieval.json (upload it to Drive next to the panel file)
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(HERE))
from trim_footers import trim  # Kevin's strip_footer_noise plus the extra markers checkpoint-250 writes

MODEL_ID = "AnnaWegmann/Style-Embedding"
MODEL_REVISION = "d7d0f5ca829316a8f5695e49dfce80b86db5e76c"
TOP_SAVED = 10


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blogs", default=str(PKG / "UPLOAD_TO_DRIVE" / "data" / "jasonlemkin_blog_cleaned.jsonl"))
    ap.add_argument("--train", default=str(PKG / "teammate_score_pack/experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl"))
    ap.add_argument("--out", default=str(PKG / "UPLOAD_TO_DRIVE" / "data" / "rags_retrieval.json"))
    ap.add_argument("--cache", default=str(PKG / "results" / "rags" / "train_embeddings.npy"))
    args = ap.parse_args()

    blogs = read_jsonl(args.blogs)
    train = read_jsonl(args.train)
    assert all(r["split"] == "train" for r in train), "included_train must be train rows only"
    ids = [r["id"] for r in train]
    texts = []
    for r in train:
        content = blogs[int(r["id"].split(":")[1]) - 1]["content"]
        texts.append(trim(content))
    print(f"train-owned blogs: {len(ids)} | median words {int(np.median([len(t.split()) for t in texts]))}")

    cache = pathlib.Path(args.cache)
    if cache.is_file():
        emb = np.load(cache)
        assert emb.shape[0] == len(ids), "cached embeddings do not match the train list; delete the cache"
        print("loaded cached embeddings", emb.shape)
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device="cpu")
        model.max_seq_length = 512
        started = time.time()
        emb = model.encode(texts, batch_size=16, show_progress_bar=True, convert_to_numpy=True)
        print(f"encoded in {time.time() - started:.0f} s", emb.shape)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, emb)

    centroid = emb.mean(axis=0)
    cos = (emb @ centroid) / (np.linalg.norm(emb, axis=1) * np.linalg.norm(centroid) + 1e-12)
    order = np.argsort(-cos)
    ranking = [{"rank": i + 1, "id": ids[j], "cosine": round(float(cos[j]), 5), "title": train[j]["title"],
                "words": len(texts[j].split())} for i, j in enumerate(order[:25])]
    for row in ranking[:10]:
        print(row)
    print("cosine range over all train docs:", round(float(cos.min()), 4), "to", round(float(cos.max()), 4),
          "| top-10 gap:", round(float(cos[order[0]] - cos[order[9]]), 4))

    out = {
        "method": "RAGs to Style (adapted): cosine to the mean Wegmann style embedding",
        "paper": "RAGs to Style, PERSONALIZE 2024 (2024.personalize-1.11); encoder from Wegmann et al. 2022 (repl4nlp-1.26)",
        "encoder": {"model_id": MODEL_ID, "revision": MODEL_REVISION, "max_seq_length": 512,
                    "input": "footer-scrubbed blog body, first 512 tokens"},
        "profile": "1,829 train-owned blogs (included_train.jsonl); validation and test blogs not read",
        "n_profile_docs": len(ids),
        "ranking_top25": ranking,
        "examples": [{"rank": i + 1, "id": ids[j], "title": train[j]["title"], "cosine": round(float(cos[j]), 5),
                      "text": texts[j]} for i, j in enumerate(order[:TOP_SAVED])],
        "notes": ["The ranking does not depend on the title: the average vector is the same for every prompt, so every "
                  "panel title gets the same examples. That is how the paper's method works.",
                  "Not the paper's full result: no Flan-T5 training."],
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    digest = hashlib.sha256(pathlib.Path(args.out).read_bytes()).hexdigest()
    print("saved", args.out, "sha256", digest)


if __name__ == "__main__":
    main()
