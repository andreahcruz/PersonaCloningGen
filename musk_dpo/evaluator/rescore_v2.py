"""Rescore saved model outputs with the v2 (typography-normalized) evaluator, add pairwise comparisons between every
model pair, and a "habits vs Elon" table that does not depend on the classifier.

    python -X utf8 rescore_v2.py --run ../eval_runs/musk_eval_val_full --models base dpo dpo_full dpo_mixed
"""
import argparse
import json
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from musk_eval import REF_NAME, Scorer, evaluate, rj  # noqa: E402
from stats import summarize_paired  # noqa: E402

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
HABITS = {
    "hashtag": lambda t: bool(re.search(r"#\w", t)),
    "exclamation": lambda t: "!" in t,
    "ALL CAPS word (4+ letters)": lambda t: bool(re.search(r"\b[A-Z]{4,}\b", t)),
    "emoji": lambda t: bool(EMOJI.search(t)),
    "&": lambda t: "&" in t,
    "opens with a quote mark": lambda t: t.strip()[:1] in "\"“",
    "curly apostrophe or quote": lambda t: any(c in t for c in "’‘“”"),
    "ends without . ! ?": lambda t: t.strip().rstrip("\"”")[-1:] not in ".!?",
    "multi-line": lambda t: "\n" in t.strip(),
}
PAIRS = [("base", "dpo"), ("base", "dpo_full"), ("base", "dpo_mixed"), ("dpo", "dpo_full"), ("dpo", "dpo_mixed"), ("dpo_full", "dpo_mixed"),
         ("base", "sft"), ("base", "sft_dpo"), ("sft", "sft_dpo"), ("dpo_mixed", "sft"), ("dpo_mixed", "sft_dpo")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    root = HERE.parent
    prompts = {r["id"]: r for r in rj(root / "eval" / f"eval_prompts_{a.split}.jsonl")}
    refs = {r["id"]: r["reference"] for r in rj(root / "eval" / "eval_refs.jsonl") if r["id"] in prompts}
    sources = [(m, rj(run / f"{m}.jsonl")) for m in a.models]
    summary, results = evaluate(prompts, refs, sources, run / "results_v2", compare=("base", a.models[-1]),
                                prompts_file=f"eval_prompts_{a.split}.jsonl", scorer=Scorer(device="cpu"))
    by = {m: {s["id"]: s for s in sc} for m, sc in results.items()}
    pairs = {}
    for x, y in PAIRS:
        if x in by and y in by:
            ids = sorted(set(by[x]) & set(by[y]))
            pairs[f"{y} minus {x}"] = {m: summarize_paired([by[y][i][m] - by[x][i][m] for i in ids], ids)
                                       for m in ("p_musk_style", "p_musk_all", "sim_to_reference", "entail_max")}
    raw = {m: {r["id"]: r["output"] for r in rows} for m, rows in sources}
    raw[REF_NAME] = refs
    habits = {h: {m: round(sum(f(raw[m][i]) for i in prompts) / len(prompts), 3) for m in raw} for h, f in HABITS.items()}
    habits["median words"] = {m: statistics.median(len(raw[m][i].split()) for i in prompts) for m in raw}
    summary["evaluator_version"] = "v2-typography"
    summary["all_pairs"] = pairs
    summary["habits"] = habits
    (run / "results_v2" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for k, v in pairs.items():
        r = v["p_musk_style"]
        c = v["sim_to_reference"]
        print(f"{k:24s} style {r['mean_diff']:+.3f} ({r['ci_low']:+.3f} to {r['ci_high']:+.3f}, p {r['p_value']})"
              f" | content {c['mean_diff']:+.3f} ({c['ci_low']:+.3f} to {c['ci_high']:+.3f})")
    print(json.dumps(habits, indent=1))


if __name__ == "__main__":
    main()
