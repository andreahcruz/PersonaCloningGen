"""Mixed-negatives DPO file: the length-balanced paraphrase pairs plus the base model's own posts as extra rejected
answers (same brief prompts, same QA, same length cap). Teaches "not a plain rewrite" AND "not generic LLM social voice".

    python -X utf8 make_mixed.py --dir ../full_out --max-ratio 1.25 --exclude ../pilot_out/manual_exclusions.json
"""
import argparse
import json
import pathlib
import random
import re
import statistics

HASHTAG = re.compile(r"#\w")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def rate(texts, f):
    return round(sum(map(f, texts)) / len(texts), 3) if texts else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--max-ratio", type=float, default=1.25)
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--seed", type=int, default=298)
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    excl = set()
    if a.exclude:
        excl = {(e["id"], e["prompt_type"], e["rejected_type"])
                for e in json.loads(pathlib.Path(a.exclude).read_text(encoding="utf-8"))["exclusions"]}
    para = load(d / "dpo_pilot_brief_paraphrase_lenbal.jsonl")
    base_all = load(d / "dpo_pilot_brief_base.jsonl")
    base = [r for r in base_all if r["qa"]["len_ratio"] <= a.max_ratio and (r["id"], "brief", "base") not in excl]
    rows = para + base
    random.Random(a.seed).shuffle(rows)            # mix the two kinds through the epoch
    out = d / "dpo_full_brief_mixed.jsonl"
    with open(out, "w", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "file": out.name, "pairs": len(rows), "paraphrase_pairs": len(para), "base_pairs": len(base),
        "base_before_length_cap": len(base_all), "tweets": len({r["id"] for r in rows}),
        "mean_len_ratio": round(statistics.fmean(r["qa"]["len_ratio"] for r in rows), 3),
        "hashtag_share": {"chosen": rate([r["chosen"] for r in rows], lambda t: bool(HASHTAG.search(t))),
                          "rejected_paraphrase": rate([r["rejected"] for r in para], lambda t: bool(HASHTAG.search(t))),
                          "rejected_base": rate([r["rejected"] for r in base], lambda t: bool(HASHTAG.search(t)))},
        "exclaim_share": {"chosen": rate([r["chosen"] for r in rows], lambda t: "!" in t),
                          "rejected_paraphrase": rate([r["rejected"] for r in para], lambda t: "!" in t),
                          "rejected_base": rate([r["rejected"] for r in base], lambda t: "!" in t)},
        "split_check": sorted({r["split"] for r in rows}),
    }
    (d / "mixed_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
