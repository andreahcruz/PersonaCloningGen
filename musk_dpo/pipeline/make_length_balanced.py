"""Length-balanced DPO files: keep paraphrase pairs whose rejected answer is at most MAX_RATIO x the tweet's length.

Formal rewrites run longer than tweets; if rejected answers are systematically longer, DPO can learn "shorter wins"
instead of the author's style. Base-model negatives are already length-matched (their prompt states the word count).

    python -X utf8 make_length_balanced.py --dir ../pilot_out --max-ratio 1.25
"""
import argparse
import json
import pathlib
import statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--max-ratio", type=float, default=1.25)
    ap.add_argument("--exclude", default=None, help="manual_exclusions.json: pairs removed after reading them by hand")
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    summary = {}
    excl = set()
    if a.exclude:
        excl = {(e["id"], e["prompt_type"], e["rejected_type"]) for e in json.loads(pathlib.Path(a.exclude).read_text(encoding="utf-8"))["exclusions"]}
    for ptype in ("brief", "title"):
        src = d / f"dpo_pilot_{ptype}_paraphrase.jsonl"
        rows = [json.loads(l) for l in open(src, encoding="utf-8")]
        keep = [r for r in rows if r["qa"]["len_ratio"] <= a.max_ratio and (r["id"], ptype, "paraphrase") not in excl]
        out = d / f"dpo_pilot_{ptype}_paraphrase_lenbal.jsonl"
        with open(out, "w", encoding="utf-8") as h:
            for r in keep:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
        rr = [r["qa"]["len_ratio"] for r in keep]
        summary[f"{ptype}+paraphrase"] = {"before": len(rows), "kept": len(keep), "max_ratio": a.max_ratio,
                                          "removed_by_hand": sum((r["id"], ptype, "paraphrase") in excl for r in rows),
                                          "mean_ratio": round(statistics.fmean(rr), 3),
                                          "share_rejected_longer_5pct": round(sum(x > 1.05 for x in rr) / len(rr), 3),
                                          "share_rejected_shorter_5pct": round(sum(x < 0.95 for x in rr) / len(rr), 3)}
    (d / "length_balanced_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
