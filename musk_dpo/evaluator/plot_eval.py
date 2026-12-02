"""Make the evaluation charts from a musk_eval.py results folder (laptop or Colab).

    python -X utf8 plot_eval.py --results ../eval/results_val --models base dpo --compare base dpo \
        --prompts ../eval/eval_prompts_val.jsonl --refs ../eval/eval_refs.jsonl
Writes <results>/charts/: 1_scorecard.png, 2_style_distribution.png, 3_paired_difference.png, 4_prompt_by_prompt.png,
5_examples.csv.
"""
import argparse
import json

from eval_charts import all_charts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="models in a fixed order (that order sets the colours)")
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--refs", default=None)
    a = ap.parse_args()
    prompts = {json.loads(l)["id"]: json.loads(l) for l in open(a.prompts, encoding="utf-8")} if a.prompts else None
    refs = {json.loads(l)["id"]: json.loads(l)["reference"] for l in open(a.refs, encoding="utf-8")} if a.refs else None
    for f in all_charts(a.results, a.models, a.compare, prompts, refs):
        print("wrote", f)


if __name__ == "__main__":
    main()
