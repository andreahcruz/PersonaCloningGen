"""Two authorship classifiers trained on DISJOINT halves of the training data, for best-of-N on the validation panel.

Half A may be used to select drafts; half B is only used to evaluate the selection, so a gain under B is not the
selector grading its own picks. Each half gets half of the real Lemkin TRAIN posts (split by post), half of the Paul
Graham train essays and half of the Colab plain-Llama negatives. Same model as the main pipeline (style view, C=1).
Every draft gets the mean P(Lemkin) over its non-overlapping 100-word windows. Proxy for style, never proof of authorship.

    python -X utf8 classifier_halves.py --set ctrl_c0=../colab_research/results/checkpoint250_trimmed_finished/drafts.jsonl \
        --set lh_c0=... --out ../colab_research/results/classifier_halves
"""
import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from data import lemkin_windows, pg_windows  # noqa: E402
from textprep import first_window, windows  # noqa: E402
from run_pipeline import fit_model  # noqa: E402

SIZE, C, VIEW = 100, 1.0, "style"
NEG = ROOT / "outputs_colab" / "llm_negatives_clean.jsonl"


def half_of(doc: str) -> str:
    return "A" if int(hashlib.sha256(doc.encode()).hexdigest(), 16) % 2 == 0 else "B"


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, metavar="NAME=drafts.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    neg = [{"text": w, "doc": f"ext:{i}", "label": 0, "src": "llm"}
           for i, r in enumerate(read_jsonl(NEG)) if r.get("medium", "blog") in ("blog", "talk")
           for w in windows(r["text"], SIZE)]
    pool = lemkin_windows("blog", "train", SIZE, first_only=False) + pg_windows("train", SIZE) + neg
    halves = {h: [w for w in pool if half_of(w["doc"]) == h] for h in "AB"}
    docs = {h: {w["doc"] for w in halves[h]} for h in "AB"}
    assert not docs["A"] & docs["B"], "a document is in both halves"
    models = {h: fit_model(VIEW, halves[h], C) for h in "AB"}

    # Sanity: each half on real held-out (validation split) post openings and on the other half's negatives.
    real_val = [w["text"] for w in lemkin_windows("blog", "validation", SIZE, first_only=True, roles=("opening", "unchanged"))]
    info = {"view": VIEW, "C": C, "window_words": SIZE,
            "train_windows": {h: len(halves[h]) for h in "AB"},
            "train_docs": {h: len(docs[h]) for h in "AB"},
            "lemkin_docs": {h: len({w["doc"] for w in halves[h] if w["label"] == 1}) for h in "AB"}}
    for h in "AB":
        other = "B" if h == "A" else "A"
        neg_other = [w["text"] for w in halves[other] if w["label"] == 0][:3000]
        info[f"{h}_real_validation_mean"] = round(float(np.mean(models[h](real_val))), 3)
        info[f"{h}_other_half_negatives_mean"] = round(float(np.mean(models[h](neg_other))), 3)

    rows = []
    for spec in args.set:
        name, path = spec.split("=", 1)
        for r in read_jsonl(path):
            ws = windows(r["text"], SIZE) or [first_window(r["text"], SIZE) or r["text"]]
            rows.append({"set": name, "id": r["id"], "item": f"{r['panel_id']}|{r['seed']}",
                         "p_A": float(np.mean(models["A"](ws))), "p_B": float(np.mean(models["B"](ws)))})
    info["n_drafts"] = len(rows)
    a, b = np.array([r["p_A"] for r in rows]), np.array([r["p_B"] for r in rows])
    info["corr_A_B_on_drafts"] = round(float(np.corrcoef(a, b)[0, 1]), 3)
    p = pathlib.Path(args.out)
    p.mkdir(parents=True, exist_ok=True)
    (p / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    with open(p / "per_draft.jsonl", "w", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
