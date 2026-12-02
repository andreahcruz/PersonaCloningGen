"""Turn the Colab "briefs_only" run into evaluation prompt files (and a separate, private reference file).

For each held-out tweet the best of its two briefs is kept, with the same checks as the DPO pipeline: not UNCLEAR,
8-90 words, no 5+ word run copied from the tweet (names and numbers aside), no "using the phrase ...", on topic, and
Qwen's brief check (covers the content, adds nothing, keeps the stance, standalone). Tweets with no passing brief
are left out and listed.

Writes to ../eval/:
  eval_prompts_val.jsonl, eval_prompts_test.jsonl, eval_prompts_chrono_test.jsonl   id, split, prompt (give these to
                                                                                    whoever generates)
  eval_refs.jsonl         id, split, reference (the real tweet: only the evaluator reads it, never a model)
  eval_prompts_report.json

    python -X utf8 make_eval_prompts.py --gen ../musk_eval_briefs/generations.jsonl
"""
import argparse
import collections
import hashlib
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
from qa_and_build import entities, longest_common_run, words  # noqa: E402  same helpers as the DPO checks


def brief_fails(g, b, sim):
    f = []
    if b.get("unclear"):
        return ["brief_unclear"]
    if not b.get("brief"):
        return ["brief_empty"]
    if not 8 <= len(words(b["brief"])) <= 90:
        f.append("brief_length")
    run = [w for w in longest_common_run(b["brief"], g["text"]) if not w.isdigit() and w not in entities(g["text"])]
    if len(run) >= 5 or re.search(r"(using|use) the (phrase|word)s?\b", b["brief"], re.I):
        f.append("brief_copies_wording")
    if sim < 0.45:
        f.append("brief_off_topic")
    if re.search(r"\b(no (specific|particular)|not (mentioned|specified|stated)|no (date|number|opinion|context)s?\b)", b["brief"], re.I):
        f.append("brief_mentions_missing_things")
    jp = ((g.get("judge") or {}).get(f"brief_{b['k']}") or {}).get("parsed")
    if jp is None:
        f.append("brief_judge_unparsed")
    else:
        if jp.get("covers_main_content") is False: f.append("brief_misses_content")
        if jp.get("adds_information_not_in_post") is True: f.append("brief_adds_information")
        if jp.get("keeps_stance_and_strength") is False: f.append("brief_changes_stance")
        if jp.get("standalone_for_a_writer") is False: f.append("brief_not_standalone")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", default=str(ROOT / "eval"))
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    gens = [json.loads(l) for l in open(a.gen, encoding="utf-8")]
    assert all(g["split"] in ("val", "test", "chrono_test") for g in gens), "evaluation briefs must come from held-out tweets"
    allb = [(g, b) for g in gens for b in g["briefs"]]
    e1 = emb.encode([g["text"] for g, _ in allb], normalize_embeddings=True)
    e2 = emb.encode([b.get("brief") or "-" for _, b in allb], normalize_embeddings=True)
    for (g, b), s in zip(allb, (e1 * e2).sum(axis=1)):
        b["fails"] = brief_fails(g, b, float(s))
        b["copied_run"] = len(longest_common_run(b.get("brief") or "", g["text"]))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keep, dropped = collections.defaultdict(list), []
    for g in gens:
        best = min(g["briefs"], key=lambda b: (len(b["fails"]), b["copied_run"]))
        if best["fails"]:
            dropped.append({"id": g["id"], "split": g["split"], "reasons": sorted({f for b in g["briefs"] for f in b["fails"]})})
            continue
        keep[g["split"]].append({"id": g["id"], "split": g["split"], "prompt": best["prompt"], "reference": g["text"]})
    files = {}
    for split, rows in keep.items():
        p = out / f"eval_prompts_{split}.jsonl"
        with open(p, "w", encoding="utf-8") as h:
            for r in rows:
                h.write(json.dumps({"id": r["id"], "split": r["split"], "prompt": r["prompt"]}, ensure_ascii=False) + "\n")
        files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    with open(out / "eval_refs.jsonl", "w", encoding="utf-8") as h:
        for rows in keep.values():
            for r in rows:
                h.write(json.dumps({"id": r["id"], "split": r["split"], "reference": r["reference"]}, ensure_ascii=False) + "\n")
    files["eval_refs.jsonl"] = hashlib.sha256((out / "eval_refs.jsonl").read_bytes()).hexdigest()
    rep = {"kept": {s: len(v) for s, v in keep.items()}, "dropped": len(dropped),
           "dropped_reasons": dict(collections.Counter(r for d in dropped for r in d["reasons"]).most_common()),
           "dropped_ids": dropped, "files_sha256": files,
           "rule": "val = development comparisons; test and chrono_test = final comparison only. eval_refs.jsonl is never given to a model."}
    (out / "eval_prompts_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("kept", "dropped", "dropped_reasons")}, indent=1))


if __name__ == "__main__":
    main()
