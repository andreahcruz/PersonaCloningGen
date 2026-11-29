"""Score the APR paraphrases (notebook 04) on the laptop. CPU only, no model, no network.

    python -X utf8 score_apr.py --drafts ../results/base_apr_paraphrases/drafts.jsonl --out ../results/scores_apr

For each paraphrased train article it scores BOTH the original (the untransformed control) and the paraphrase with Kevin's
october-2026.v1 evaluator (style and perspective distance to the held-out Lemkin references), then reports the paired
difference per article. Extra, own checks (labelled as ours): words kept, first-person versus third-person pronoun rate,
explicit "Lemkin" attributions per paragraph, longest word run copied from the source, and a hand-review sheet for the
quote-heavy articles (the risk is a guest's claim moved onto Lemkin).

The copy-index gate is built WITHOUT the paraphrased articles, otherwise every original would trivially "copy" itself.
This is a transform check, not a draft evaluation: the originals are train articles, so gates and "closer to Lemkin" mean
something different here. Read the numbers as "how far does the paraphrase move from his own wording and voice".
"""
import argparse
import csv
import difflib
import json
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parent

FIRST = re.compile(r"\b(I|I[’']m|I[’']ve|I[’']d|I[’']ll|my|me|mine|myself|we|We|our|us|Our|My)\b")
THIRD = re.compile(r"\b(he|He|his|His|him|himself|Lemkin|Jason)\b")


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def rate(rx, text):
    return 100.0 * len(rx.findall(text)) / max(1, len(text.split()))


def longest_shared_run(a, b):
    wa, wb = a.split(), b.split()
    m = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
    return max((blk.size for blk in m.get_matching_blocks()), default=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(PKG / "teammate_score_pack"))
    ap.add_argument("--blogs", default=str(PKG / "UPLOAD_TO_DRIVE" / "data" / "jasonlemkin_blog_cleaned.jsonl"))
    ap.add_argument("--articles", default=str(PKG / "UPLOAD_TO_DRIVE" / "data" / "apr_articles.json"))
    ap.add_argument("--drafts", required=True)
    ap.add_argument("--out", default=str(PKG / "results" / "scores_apr"))
    args = ap.parse_args()

    pack_dir = pathlib.Path(args.pack).resolve()
    sys.path.insert(0, str(pack_dir))
    from host_finetune import persona_evaluator as pe
    from host_finetune import unified_eval as ue
    from eval_tools.bootstrap_ci import summarize_paired

    assert pe.policy()["active_profile"] == "october-2026.v1"
    dataset = read_jsonl(pack_dir / "experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl")
    assignments = read_jsonl(pack_dir / "experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl")
    dispositions = read_jsonl(pack_dir / "experiments/EXP-20261003-003-complete-source-sft-v3/raw/dispositions.jsonl")
    pack = pe.build_reference_pack(dataset, assignments, dispositions)

    arts = {a["id"]: a for a in json.loads(pathlib.Path(args.articles).read_text(encoding="utf-8"))["articles"]}
    rows = read_jsonl(args.drafts)
    used = {r["id"] for r in rows}
    blogs = read_jsonl(args.blogs)
    train = read_jsonl(pack_dir / "experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl")
    index_texts = [blogs[int(r["id"].split(":")[1]) - 1]["content"] for r in train if r["id"] not in used]
    copy_index = ue.CopyIndex(index_texts)
    print(f"reference pack ok | copy index over {len(index_texts)} train blogs (the {len(used)} paraphrased articles excluded)")

    def score(text, art_id):
        ev = ue.evaluate_row({"id": art_id, "medium": "blog", "answer": text, "prompt": "", "stop_reason": "eos"},
                             pack, copy_index, {})
        return {"style": ev["persona_style"]["distance"], "perspective": ev["perspective_fidelity"]["distance"],
                "pass_completion": ev["gates"]["completion"]["pass"], "pass_copying": ev["gates"]["copying_memorization"]["pass"]}

    per = []
    for r in rows:
        art = arts[r["id"]]
        orig, para = art["article"], r["text"]
        so, sp = score(orig, r["id"]), score(para, r["id"])
        paras = [p for p in para.split("\n") if p.strip()]
        per.append({
            "id": r["id"], "group_id": r["group_id"], "title": r["title"][:70], "quote_heavy": art["quote_heavy"],
            "words_orig": len(orig.split()), "words_para": len(para.split()),
            "style_orig": so["style"], "style_para": sp["style"], "perspective_orig": so["perspective"],
            "perspective_para": sp["perspective"], "para_complete": sp["pass_completion"], "para_stop": r.get("stop_reason"),
            "first_person_per100_orig": round(rate(FIRST, orig), 2), "first_person_per100_para": round(rate(FIRST, para), 2),
            "third_person_per100_orig": round(rate(THIRD, orig), 2), "third_person_per100_para": round(rate(THIRD, para), 2),
            "lemkin_mentions": para.count("Lemkin"),
            "paragraphs_with_attribution": f"{sum('Lemkin' in p for p in paras)}/{len(paras)}",
            "longest_run_copied_from_source": longest_shared_run(orig, para),
        })

    def mean(key, subset=None):
        vals = [p[key] for p in (subset or per) if p[key] is not None]
        return round(statistics.fmean(vals), 3) if vals else None

    summary = {"n_articles": len(per), "n_quote_heavy": sum(p["quote_heavy"] for p in per),
               "means": {k: mean(k) for k in ("style_orig", "style_para", "perspective_orig", "perspective_para",
                                              "first_person_per100_orig", "first_person_per100_para",
                                              "third_person_per100_orig", "third_person_per100_para",
                                              "words_orig", "words_para", "longest_run_copied_from_source")},
               "paragraph_complete": sum(bool(p["para_complete"]) for p in per),
               "stopped_at_cap": sum(p["para_stop"] == "length_cap" for p in per),
               "median_lemkin_mentions": statistics.median(p["lemkin_mentions"] for p in per), "paired": {}}
    for metric in ("style", "perspective"):
        diffs = [p[f"{metric}_para"] - p[f"{metric}_orig"] for p in per]
        res = summarize_paired(diffs, [p["group_id"] for p in per])
        summary["paired"][metric] = res
    summary["limits"] = [
        "Train articles, not validation drafts: this checks the transform, it is not a model result.",
        "Paraphrase-only: no SFT was run.",
        "Pronoun rates and 'Lemkin' counts are our own checks, not Kevin's metrics.",
        "Attribution correctness needs a human read; the review sheet lists the lines to check."]

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_article.csv", "w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(per[0]))
        w.writeheader(); w.writerows(per)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # hand-review sheet: quote-heavy articles first
    lines = ["# APR attribution review sheet", "",
             "For each article: lines of the ORIGINAL that quote or name another speaker, then the lines of the PARAPHRASE that "
             "attribute something to Lemkin. Mark each paraphrase line OK / WRONG (a guest's claim given to Lemkin) / DROPPED.", ""]
    for p in sorted(per, key=lambda p: (not p["quote_heavy"], p["id"])):
        orig = arts[p["id"]]["article"]
        para = next(r for r in rows if r["id"] == p["id"])["text"]
        lines += [f"## {p['id']} | {p['title']} | quote-heavy: {p['quote_heavy']}", "", "**Original lines naming or quoting another speaker:**"]
        sp = [s for s in re.split(r"(?<=[.!?])\s+|\n", orig) if re.search(r"[“\"]|\b(said|says|told|according to|explained)\b", s)]
        lines += [f"- {s.strip()[:300]}" for s in sp[:8]] or ["- (none found)"]
        lines += ["", "**Paraphrase lines that attribute to Lemkin:**"]
        al = [s for s in re.split(r"(?<=[.!?])\s+|\n", para) if "Lemkin" in s]
        lines += [f"- {s.strip()[:300]}" for s in al[:8]] or ["- (none)"]
        lines += [""]
    (out / "ATTRIBUTION_REVIEW.md").write_text("\n".join(lines), encoding="utf-8")

    m = summary["means"]
    print(f"\n{summary['n_articles']} articles ({summary['n_quote_heavy']} quote-heavy) | paraphrase complete {summary['paragraph_complete']} | at token cap {summary['stopped_at_cap']}")
    print(f"style distance  original {m['style_orig']} -> paraphrase {m['style_para']}   (lower = closer to Lemkin)")
    print(f"perspective     original {m['perspective_orig']} -> paraphrase {m['perspective_para']}")
    print(f"first-person per 100 words {m['first_person_per100_orig']} -> {m['first_person_per100_para']} | third-person {m['third_person_per100_orig']} -> {m['third_person_per100_para']}")
    print(f"words {m['words_orig']} -> {m['words_para']} | longest run copied from source: mean {m['longest_run_copied_from_source']} words | median 'Lemkin' mentions {summary['median_lemkin_mentions']}")
    for metric, res in summary["paired"].items():
        print(f"paired {metric}: paraphrase minus original = {res['mean_diff']} (95% {res['ci_low']} to {res['ci_high']}), p {res['p_value']}")
    print("saved:", out)


if __name__ == "__main__":
    main()
