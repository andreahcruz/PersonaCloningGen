"""Does a train-only judge agree with the frozen style score? (development check, CPU only)

The judge must never see the held-out reference posts or the frozen scores. Here it is the same kind of surface-count
distance Kevin's voice_distance.py defines, but measured against TRAIN-owned unchanged Lemkin blog posts
(gold-overlap families removed), i.e. approved training documents only. The frozen october-2026.v1 score is computed
alongside ONLY to measure agreement on drafts that already exist; it is never an input to the judge.

    python -X utf8 selector_check.py --set ctrl=../results/checkpoint250_trimmed_finished/drafts.jsonl \
        --set lh=../results/checkpoint250_length_hint_trimmed_finished/drafts.jsonl --out ../results/selector_check
"""
import argparse
import itertools
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parent


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_pack(pack_dir):
    sys.path.insert(0, str(pack_dir))
    from host_finetune import persona_evaluator as pe
    from host_finetune import unified_eval as ue
    from host_finetune import voice_distance as vd
    from host_finetune.train_only_index import blocked_group_ids, assignment_rows
    exp = pack_dir / "experiments"
    dataset = read_jsonl(exp / "EXP-20261003-004-relabel-continuations/raw/dataset.jsonl")
    assignments = read_jsonl(exp / "EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl")
    dispositions = read_jsonl(exp / "EXP-20261003-003-complete-source-sft-v3/raw/dispositions.jsonl")
    frozen = pe.build_reference_pack(dataset, assignments, dispositions)["media"]["blog"]
    # Train-only judge references: every unchanged TRAIN blog post outside the gold-overlap families.
    blocked = blocked_group_ids(assignments, dispositions)
    records = assignment_rows(assignments)
    train_posts, heldout_posts = [], set()
    for row, rec in zip(dataset, records):
        if rec.get("source_platform") != "blog" or rec.get("sft_role") != "unchanged":
            continue
        text = (row.get("output") or "").strip()
        if not text:
            continue
        if rec.get("split") == "train" and rec.get("group_id") not in blocked:
            train_posts.append(text)
        elif rec.get("split") != "train":
            heldout_posts.add(text)
    assert not heldout_posts & set(train_posts), "a held-out post leaked into the judge references"
    judge = {"style": vd.reference_profile(train_posts, vd.STYLE_FEATURE_NAMES),
             "persp": vd.reference_profile(train_posts, vd.PERSPECTIVE_FEATURE_NAMES), "n_posts": len(train_posts)}
    return vd, frozen, judge


def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(PKG / "teammate_score_pack"))
    ap.add_argument("--set", action="append", required=True, metavar="NAME=drafts.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    vd, frozen, judge = load_pack(pathlib.Path(args.pack).resolve())
    print(f"judge references: {judge['n_posts']} train-owned unchanged Lemkin blog posts (no held-out text)")

    rows = []
    for spec in args.set:
        name, path = spec.split("=", 1)
        for r in read_jsonl(path):
            t = r["text"]
            rows.append({"set": name, "item": f"{r['panel_id']}|{r['seed']}", "panel_id": r["panel_id"],
                         "words": len(t.split()),
                         "judge_style": vd.style_distance(t, judge["style"]),
                         "judge_persp": vd.style_distance(t, judge["persp"]),
                         "frozen_style": vd.style_distance(t, frozen["style_profile"]),
                         "frozen_persp": vd.style_distance(t, frozen["perspective_profile"])})

    out = {"n_drafts": len(rows), "judge_reference_posts": judge["n_posts"]}
    for j, f in (("judge_style", "frozen_style"), ("judge_persp", "frozen_persp")):
        out[f"spearman_{j}_vs_{f}"] = round(spearman([r[j] for r in rows], [r[f] for r in rows]), 3)
    # Within-item agreement: for every pair of candidates of the same title+seed, does the judge order them like
    # the frozen score? This is what selection needs, independent of between-title differences.
    by_item = {}
    for r in rows:
        by_item.setdefault(r["item"], []).append(r)
    for j, f in (("judge_style", "frozen_style"),):
        agree = total = 0
        for cands in by_item.values():
            for a, b in itertools.combinations(cands, 2):
                if a[f] == b[f]:
                    continue
                total += 1
                agree += (a[j] < b[j]) == (a[f] < b[f])
        out["pairwise_agreement_style"] = {"pairs": total, "agree": agree, "rate": round(agree / total, 3) if total else None}
    # Selection simulation over the candidates that exist: pick the lowest judge_style per item.
    picked = [min(c, key=lambda r: r["judge_style"]) for c in by_item.values()]
    oracle = [min(c, key=lambda r: r["frozen_style"]) for c in by_item.values()]
    out["items"] = len(by_item)
    out["candidates_per_item"] = round(statistics.fmean(len(c) for c in by_item.values()), 2)
    for name in sorted({r["set"] for r in rows}):
        mine = [r for r in rows if r["set"] == name]
        out[f"mean_frozen_style_{name}"] = round(statistics.fmean(r["frozen_style"] for r in mine), 4)
    out["mean_frozen_style_judge_pick"] = round(statistics.fmean(r["frozen_style"] for r in picked), 4)
    out["mean_frozen_persp_judge_pick"] = round(statistics.fmean(r["frozen_persp"] for r in picked), 4)
    out["mean_frozen_style_oracle_pick_DIAGNOSTIC_ONLY"] = round(statistics.fmean(r["frozen_style"] for r in oracle), 4)
    out["judge_pick_counts"] = {s: sum(r["set"] == s for r in picked) for s in sorted({r["set"] for r in rows})}
    p = pathlib.Path(args.out)
    p.mkdir(parents=True, exist_ok=True)
    (p / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    with open(p / "per_draft.jsonl", "w", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
