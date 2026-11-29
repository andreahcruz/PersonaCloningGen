"""Best-of-N selection on the 12-title validation panel with train-only judges, plus compute-matched baselines.

Selectors (fixed before looking at the frozen scores of the new candidates):
  judge      lowest train-profile surface distance (selector_check.py; 211 train posts, no held-out text)
  clfA       highest P(Lemkin) from authorship classifier half A (classifier_halves.py)
  combined   lowest sum of within-item ranks of judge (low = good) and clfA (high = good); ties -> judge
  length     closest to 689 words (median train blog) - a simple compute-matched baseline
  random     expected value of a uniformly random pick (= mean over the candidates) - compute-matched baseline
Pools: "all4" = control c0, c1 and length_hint c0, c1; "lh2" = length_hint c0, c1 only.
Evaluation: the frozen evaluator (score_drafts.py, official) and classifier half B (never used to select).
Writes one drafts.jsonl per (pool, selector) so score_drafts.py can score them.

    python -X utf8 bestofn.py --out ../results/bestofn_n4
"""
import argparse
import json
import pathlib
import statistics

R = pathlib.Path(__file__).resolve().parent.parent / "results"
SETS = {"ctrl_c0": R / "checkpoint250_trimmed_finished/drafts.jsonl",
        "ctrl_c1": R / "checkpoint250_c1_trimmed_finished/drafts.jsonl",
        "lh_c0": R / "checkpoint250_length_hint_trimmed_finished/drafts.jsonl",
        "lh_c1": R / "checkpoint250_length_hint_c1_trimmed_finished/drafts.jsonl"}
POOLS = {"all4": list(SETS), "lh2": ["lh_c0", "lh_c1"]}
TARGET_WORDS = 689


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def ranks(values, reverse=False):
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=reverse)
    out = [0] * len(values)
    for pos, i in enumerate(order):
        out[i] = pos
    return out


SELECT = {
    "judge": lambda c: min(c, key=lambda x: x["judge_style"]),
    "clfA": lambda c: max(c, key=lambda x: x["p_A"]),
    "length": lambda c: min(c, key=lambda x: abs(x["words"] - TARGET_WORDS)),
}


def combined(c):
    rj = ranks([x["judge_style"] for x in c])
    rc = ranks([x["p_A"] for x in c], reverse=True)
    return min(range(len(c)), key=lambda i: (rj[i] + rc[i], rj[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default=str(R / "selector_check_n4/per_draft.jsonl"))
    ap.add_argument("--clf", default=str(R / "classifier_halves_n4/per_draft.jsonl"))
    ap.add_argument("--set", action="append", metavar="NAME=drafts.jsonl",
                    help="candidate sets (default: the four c0/c1 sets); names starting with 'lh' form the lh2 pool")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global SETS, POOLS
    if a.set:
        SETS = {k: pathlib.Path(v) for k, v in (x.split("=", 1) for x in a.set)}
        POOLS = {"all4": list(SETS), "lh2": [k for k in SETS if k.startswith("lh")]}
    judge = {(r["set"], r["item"]): r for r in read_jsonl(a.judge)}
    clf = {(r["set"], r["item"]): r for r in read_jsonl(a.clf)}
    cand = {}
    for s, path in SETS.items():
        for d in read_jsonl(path):
            item = f"{d['panel_id']}|{d['seed']}"
            j, c = judge[(s, item)], clf[(s, item)]
            cand.setdefault(item, {})[s] = {**d, "set": s, "judge_style": j["judge_style"], "p_A": c["p_A"],
                                            "p_B": c["p_B"], "frozen_style": j["frozen_style"],
                                            "frozen_persp": j["frozen_persp"]}
    out = pathlib.Path(a.out)
    summary = {}
    for pool, sets in POOLS.items():
        for name in list(SELECT) + ["combined", "random"]:
            picks = []
            for item, by in sorted(cand.items()):
                c = [by[s] for s in sets]
                if name == "random":
                    picks.append({"frozen_style": statistics.fmean(x["frozen_style"] for x in c),
                                  "frozen_persp": statistics.fmean(x["frozen_persp"] for x in c),
                                  "p_B": statistics.fmean(x["p_B"] for x in c), "set": "mean"})
                    continue
                picks.append(c[combined(c)] if name == "combined" else SELECT[name](c))
            key = f"{pool}_{name}"
            summary[key] = {"n_candidates": len(sets),
                            "frozen_style_mean": round(statistics.fmean(p["frozen_style"] for p in picks), 4),
                            "frozen_persp_mean": round(statistics.fmean(p["frozen_persp"] for p in picks), 4),
                            "clfB_mean": round(statistics.fmean(p["p_B"] for p in picks), 4),
                            "picked_from": {s: sum(p["set"] == s for p in picks) for s in sets}}
            if name != "random":
                d = out / key
                d.mkdir(parents=True, exist_ok=True)
                with open(d / "drafts.jsonl", "w", encoding="utf-8") as h:
                    for p in picks:
                        row = {k: v for k, v in p.items() if k not in ("frozen_style", "frozen_persp", "p_B")}
                        row["arm"] = key
                        h.write(json.dumps(row, ensure_ascii=False) + "\n")
    for s in SETS:
        rows = [by[s] for by in cand.values()]
        summary[f"single_{s}"] = {"n_candidates": 1,
                                  "frozen_style_mean": round(statistics.fmean(x["frozen_style"] for x in rows), 4),
                                  "frozen_persp_mean": round(statistics.fmean(x["frozen_persp"] for x in rows), 4),
                                  "clfB_mean": round(statistics.fmean(x["p_B"] for x in rows), 4)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("%-18s %3s %8s %8s %7s" % ("arm", "N", "style", "persp", "clfB"))
    for k, v in summary.items():
        print("%-18s %3d %8.4f %8.4f %7.4f" % (k, v["n_candidates"], v["frozen_style_mean"], v["frozen_persp_mean"], v["clfB_mean"]))


if __name__ == "__main__":
    main()
