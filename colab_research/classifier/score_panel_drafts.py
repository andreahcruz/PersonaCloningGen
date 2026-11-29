"""Independent second judge for the 12-title validation panel: P(looks like Lemkin) from the authorship classifier.

Trained once on Kevin's TRAIN split only (real Lemkin blog windows, gold-overlap families removed) against Paul Graham
train essays and the 900 plain-Llama texts made on Colab. It shares no features or references with Kevin's frozen
style distance (TF-IDF on masked function words and punctuation, not z-scored surface counts), so agreement with that
score is evidence, not circularity. Development check only; a proxy, never proof of authorship.

    python -X utf8 score_panel_drafts.py --arm control=../colab_research/results/checkpoint250_trimmed_finished/drafts.jsonl \
        --arm picked=../colab_research/results/bo2_ctrl_lh_judge/drafts.jsonl --out ../colab_research/results/classifier_bo2
"""
import argparse
import json
import pathlib
import random
import statistics
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from data import lemkin_windows, pg_windows  # noqa: E402
from textprep import first_window, windows  # noqa: E402
from run_pipeline import fit_model  # noqa: E402

SIZE = 100
C = 1.0
NEG = ROOT / "outputs_colab" / "llm_negatives_clean.jsonl"


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def sign_flip_p(diffs, n=20000, seed=0):
    rng = random.Random(seed)
    obs = abs(statistics.fmean(diffs))
    hits = sum(abs(statistics.fmean([d if rng.random() < .5 else -d for d in diffs])) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=drafts.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    neg = [{"text": w, "doc": f"ext:{i}", "label": 0, "src": "llm"}
           for i, r in enumerate(read_jsonl(NEG)) if r.get("medium", "blog") in ("blog", "talk")
           for w in windows(r["text"], SIZE)]
    train = lemkin_windows("blog", "train", SIZE, first_only=False) + pg_windows("train", SIZE) + neg
    models = {v: fit_model(v, train, C) for v in ("style", "style_nonum")}
    real_val = [w["text"] for w in lemkin_windows("blog", "validation", SIZE, first_only=True, roles=("opening", "unchanged"))]
    out = {"train_windows": len(train), "views": {}}
    per = {}
    for spec in args.arm:
        name, path = spec.split("=", 1)
        per[name] = {}
        for r in read_jsonl(path):
            ws = windows(r["text"], SIZE) or [first_window(r["text"], SIZE) or r["text"]]
            per[name][f"{r['panel_id']}|{r['seed']}"] = {
                v: {"first": float(m([ws[0]])[0]), "all": float(np.mean(m(ws)))} for v, m in models.items()}
    names = list(per)
    for v, m in models.items():
        res = {"real_heldout_lemkin_first100_mean": round(float(np.mean(m(real_val))), 3)}
        for basis in ("first", "all"):
            for name in names:
                res[f"{name}_{basis}_mean"] = round(statistics.fmean(x[v][basis] for x in per[name].values()), 3)
            if len(names) >= 2:
                a, b = names[0], names[1]
                titles = sorted({k.split("|")[0] for k in per[a]} & {k.split("|")[0] for k in per[b]})
                diffs = []
                for t in titles:
                    ka = [k for k in per[a] if k.startswith(t + "|")]
                    diffs.append(statistics.fmean(per[b][k][v][basis] for k in ka if k in per[b])
                                 - statistics.fmean(per[a][k][v][basis] for k in ka))
                res[f"paired_{b}_minus_{a}_{basis}"] = {"titles": len(diffs), "mean_diff": round(statistics.fmean(diffs), 4),
                                                       "titles_higher": sum(d > 0 for d in diffs),
                                                       "sign_flip_p": round(sign_flip_p(diffs), 4)}
        out["views"][v] = res
    p = pathlib.Path(args.out)
    p.mkdir(parents=True, exist_ok=True)
    (p / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (p / "per_draft.json").write_text(json.dumps(per, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
