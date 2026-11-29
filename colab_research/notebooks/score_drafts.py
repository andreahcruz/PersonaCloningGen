"""Score saved drafts with Kevin's October evaluator (october-2026.v1). CPU only, no model, no network.

    python -X utf8 score_drafts.py --arm checkpoint250=results/checkpoint250/drafts.jsonl \
                                   --arm base=results/base/drafts.jsonl --out results/scores

What it reports (all from Kevin's own functions in host_finetune/persona_evaluator.py and eval_tools/bootstrap_ci.py):
  * per draft: surface-style distance and perspective distance to the held-out Lemkin references (lower = closer),
    plus his gates: completion, length band, copying (8-word index over train-owned blogs)
  * per arm: mean distances over all drafts and over gate-passing drafts only
  * paired difference between two arms, by panel title (mean over seeds), clustered by source family

Limits it keeps in the output: 12 titles x 2 seeds is a development panel, style distance is not an authorship
probability, and no draft here is a test of the closed 32-topic set.
"""
import argparse
import csv
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parent


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(PKG / "teammate_score_pack"), help="Kevin's teammate_score_pack folder")
    ap.add_argument("--blogs", default=str(PKG / "UPLOAD_TO_DRIVE" / "data" / "jasonlemkin_blog_cleaned.jsonl"))
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=drafts.jsonl")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired difference B minus A (default: first two arms)")
    ap.add_argument("--out", default=str(PKG / "results" / "scores"))
    args = ap.parse_args()

    pack_dir = pathlib.Path(args.pack).resolve()
    sys.path.insert(0, str(pack_dir))
    from host_finetune import persona_evaluator as pe
    from host_finetune import unified_eval as ue
    from eval_tools.bootstrap_ci import summarize_paired

    policy = pe.policy()
    assert policy["active_profile"] == "october-2026.v1", policy["active_profile"]

    # Reference pack: held-out Lemkin profiles from Kevin's tables. Train text is never a style reference.
    dataset = read_jsonl(pack_dir / "experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl")
    assignments = read_jsonl(pack_dir / "experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl")
    dispositions = read_jsonl(pack_dir / "experiments/EXP-20261003-003-complete-source-sft-v3/raw/dispositions.jsonl")
    pack = pe.build_reference_pack(dataset, assignments, dispositions)
    blog = pack["media"]["blog"]
    assert blog["style_role"] == "selector" and blog["perspective_role"] == "selector", "blog profile is not calibrated"

    # Copy index over train-owned article bodies (id "blog:N" is line N of the cleaned blog file).
    blogs = read_jsonl(args.blogs)
    train = read_jsonl(pack_dir / "experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl")
    train_texts = [blogs[int(r["id"].split(":")[1]) - 1]["content"] for r in train]
    copy_index = ue.CopyIndex(train_texts)
    print(f"reference pack ok | blog profile docs {blog['n_profile']} | copy index over {len(train_texts)} train blogs")

    specs = {}
    arms = {}
    per_draft = []
    for spec in args.arm:
        name, path = spec.split("=", 1)
        rows = read_jsonl(path)
        arms[name] = []
        for r in rows:
            row = {"id": r["id"], "medium": "blog", "answer": r["text"], "prompt": r["prompt"],
                   "stop_reason": r.get("stop_reason")}
            ev = ue.evaluate_row(row, pack, copy_index, specs)
            out = {
                "arm": name, "id": r["id"], "panel_id": r["panel_id"], "group_id": r["group_id"],
                "seed": r["seed"], "words": r["words"], "new_tokens": r.get("new_tokens"), "stop_reason": r.get("stop_reason"),
                "style_distance": ev["persona_style"]["distance"],
                "perspective_distance": ev["perspective_fidelity"]["distance"],
                "pass_completion": ev["gates"]["completion"]["pass"],
                "pass_length_band": ev["gates"]["format"]["pass"],
                "pass_copying": ev["gates"]["copying_memorization"]["pass"],
                "longest_copied_span": ev["gates"]["copying_memorization"]["longest_shared_word_span"],
                "eligible_for_ranking": ev["eligible_for_ranking"],
            }
            arms[name].append(out)
            per_draft.append(out)

    def mean(values):
        values = [v for v in values if v is not None]
        return round(statistics.fmean(values), 4) if values else None

    summary = {"profile": policy["active_profile"], "arms": {}, "limits": [
        "12 titles x 2 seeds is a development panel, not an independent test.",
        "Style distance is mean absolute z distance to held-out Lemkin references; it is not an authorship probability.",
        "Gate-passing means completion, 40-1200 word band and no copied span of 12 or more words.",
        "The closed 32-topic test was not used."]}
    for name, rows in arms.items():
        ok = [r for r in rows if r["eligible_for_ranking"]]
        summary["arms"][name] = {
            "n_drafts": len(rows), "n_gate_passing": len(ok),
            "failed": {"completion": sum(not r["pass_completion"] for r in rows),
                       "length_band": sum(not r["pass_length_band"] for r in rows),
                       "copying": sum(not r["pass_copying"] for r in rows)},
            "stopped_at_token_cap": sum(r.get("stop_reason") == "length_cap" for r in rows),
            "style_mean_all": mean(r["style_distance"] for r in rows),
            "style_mean_gate_passing": mean(r["style_distance"] for r in ok),
            "perspective_mean_all": mean(r["perspective_distance"] for r in rows),
            "perspective_mean_gate_passing": mean(r["perspective_distance"] for r in ok),
            "words_median": int(statistics.median(r["words"] for r in rows)),
        }

    names = list(arms)
    if args.compare:
        a_name, b_name = args.compare
    elif len(names) >= 2:
        a_name, b_name = names[0], names[1]
    else:
        a_name = b_name = None
    if a_name:
        summary["paired"] = {"direction": f"{b_name} minus {a_name} (negative = {b_name} closer to Lemkin)"}
        for metric in ("style_distance", "perspective_distance"):
            for basis in ("all", "gate_passing"):
                def title_means(rows):
                    by = {}
                    for r in rows:
                        if basis == "gate_passing" and not r["eligible_for_ranking"]:
                            continue
                        if r[metric] is None:
                            continue
                        by.setdefault(r["panel_id"], []).append((r[metric], r["group_id"]))
                    return {k: (statistics.fmean(x[0] for x in v), v[0][1]) for k, v in by.items()}
                A, B = title_means(arms[a_name]), title_means(arms[b_name])
                shared = sorted(set(A) & set(B))
                diffs = [B[k][0] - A[k][0] for k in shared]
                clusters = [A[k][1] for k in shared]
                res = summarize_paired(diffs, clusters)
                res["n_titles"] = len(shared)
                summary["paired"][f"{metric}__{basis}"] = res

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores_per_draft.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_draft[0].keys()))
        writer.writeheader()
        writer.writerows(per_draft)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== per arm (lower = closer to Lemkin) ===")
    for name, s in summary["arms"].items():
        print(f"{name}: drafts {s['n_drafts']} | gate-passing {s['n_gate_passing']} | style {s['style_mean_all']} (gate-passing {s['style_mean_gate_passing']}) "
              f"| perspective {s['perspective_mean_all']} (gate-passing {s['perspective_mean_gate_passing']}) | failed {s['failed']} | cap hits {s['stopped_at_token_cap']}")
    if a_name:
        print(f"\n=== paired: {b_name} minus {a_name} ===")
        for key, res in summary["paired"].items():
            if key == "direction":
                continue
            print(f"{key}: mean diff {res['mean_diff']} (95% {res['ci_low']} to {res['ci_high']}), titles {res['n_titles']}, p {res['p_value']}")
    print("\nsaved:", out)


if __name__ == "__main__":
    main()
