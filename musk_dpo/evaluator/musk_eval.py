"""Musk evaluator, part 2: score model outputs written from held-out briefs, and compare models.

Per output (higher is better unless said otherwise):
  gates        not empty; 3-280 words (Kevin's X length band); no "Here is a tweet:" style wrapper; no prompt echo
               (8+ words copied from the brief); no copying of Musk's TRAIN tweets (an 8-word run shared with any of
               them, or the same words as a whole train tweet = memorized). A draft that fails a gate stays in the file but is not "eligible".
  style        P(Musk) from the tweet classifier, two views: "style" (content words masked, the main number) and
               "all" (words + characters).
  content      the held-out real tweet for that brief is the reference: embedding similarity, and NLI both ways
               (entailment max = says the same thing, contradiction max = says the opposite). Also similarity to the
               brief itself (did it do the task).
Per model: gate pass rate, means over all and over eligible outputs. Paired comparison of two models on the same
briefs: mean difference with a cluster bootstrap interval and a sign-flip p value (same stats code as the Lemkin work).

    python -X utf8 musk_eval.py --prompts ../eval/eval_prompts_val.jsonl --refs ../eval/eval_refs.jsonl \
        --model base=out_base.jsonl --model dpo=out_dpo.jsonl --compare base dpo --out ../eval/results_val
Model output files: one JSON per line with "id" (the prompt id) and "output" (the generated post).
"""
import argparse
import html
import json
import pathlib
import re
import statistics

from stats import summarize_paired
from textclean import clean

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
WORD = re.compile(r"[A-Za-z0-9']+")
WRAPPER = re.compile(r"^\s*(here('s| is)|sure[,!]|as elon|tweet\s*:|post\s*:)|\b(as an ai|i cannot|i can't help)\b", re.I)


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def words(t):
    return [w.lower() for w in WORD.findall(t or "")]


def grams(t, n=8):
    w = words(t)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def strip_quotes(t):
    t = (t or "").strip()
    if len(t) > 1 and t[0] in "\"“" and t[-1] in "\"”":
        t = t[1:-1].strip()
    return t


def brief_content(prompt):
    t = re.sub(r"\s*Make it a single social media post of about \d+ words\.\s*$", "", prompt or "")
    return re.sub(r"^Write a (short |joking |social media )*post (arguing|announcing|saying|stating|explaining|asking|noting|praising|criticizing|describing|discussing|expressing)?( that)?\s*", "", t, flags=re.I)


class Scorer:
    def __init__(self, device=None):
        from sentence_transformers import CrossEncoder, SentenceTransformer
        from portable_classifier import CopyIndex, PortableClassifier
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        # The portable copies give the same scores as the pickled models in any scikit-learn version (see portable_classifier.py).
        self.cls = {v: PortableClassifier(v) for v in ("style", "all")}
        self.emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
        self.nli = CrossEncoder("cross-encoder/nli-deberta-v3-base", device=device)
        self.labels = [self.nli.model.config.id2label[i].lower() for i in range(3)]
        # Hashed 8-word runs and whole-tweet strings of every train-split Musk post (short tweets have no 8-word run).
        self.copy_index = CopyIndex()

    def sims(self, a, b):
        ea = self.emb.encode(a, normalize_embeddings=True, batch_size=64)
        eb = self.emb.encode(b, normalize_embeddings=True, batch_size=64)
        return (ea * eb).sum(axis=1).tolist()

    def nli_pairs(self, pairs):
        probs = self.nli.predict(pairs, apply_softmax=True, batch_size=32)
        return [dict(zip(self.labels, map(float, p))) for p in probs]

    def score(self, rows, prompts, refs):
        outs = [strip_quotes(r.get("output") or "") for r in rows]
        cl = [clean(o) for o in outs]
        p_style = self.cls["style"].predict_proba(cl)[:, 1]
        p_all = self.cls["all"].predict_proba(cl)[:, 1]
        ref = [refs[r["id"]] for r in rows]
        pr = [prompts[r["id"]]["prompt"] for r in rows]
        s_ref = self.sims(outs, ref)
        s_brief = self.sims(outs, [brief_content(p) for p in pr])
        fwd = self.nli_pairs(list(zip(ref, outs)))
        bwd = self.nli_pairs(list(zip(outs, ref)))
        scored = []
        for r, o, ps, pa, sr, sb, f, b, p in zip(rows, outs, p_style, p_all, s_ref, s_brief, fwd, bwd, pr):
            n = len(words(o))
            g = {"not_empty": n > 0, "length_3_280": 3 <= n <= 280, "no_wrapper": not WRAPPER.search(o),
                 "no_prompt_echo": not (grams(o) & grams(p)), "no_train_copy": not self.copy_index.copies(grams(o), " ".join(words(o)) if len(words(o)) >= 3 else "")}
            scored.append({"id": r["id"], "output": o, "words": n, "gates": g, "eligible": all(g.values()),
                           "p_musk_style": round(float(ps), 4), "p_musk_all": round(float(pa), 4),
                           "sim_to_reference": round(sr, 4), "sim_to_brief": round(sb, 4),
                           "entail_max": round(max(f.get("entailment", 0), b.get("entailment", 0)), 4),
                           "contradiction_max": round(max(f.get("contradiction", 0), b.get("contradiction", 0)), 4)})
        return scored


METRICS = ("p_musk_style", "p_musk_all", "sim_to_reference", "sim_to_brief", "entail_max")


def summarize(scored):
    ok = [s for s in scored if s["eligible"]]
    out = {"n": len(scored), "eligible": len(ok), "gate_fail_counts": {g: sum(not s["gates"][g] for s in scored) for g in scored[0]["gates"]} if scored else {},
           "words_median": statistics.median(s["words"] for s in scored) if scored else None,
           "contradiction_rate": round(sum(s["contradiction_max"] > 0.5 for s in scored) / max(1, len(scored)), 3)}
    for m in METRICS:
        out[f"{m}_mean_all"] = round(statistics.fmean(s[m] for s in scored), 4) if scored else None
        out[f"{m}_mean_eligible"] = round(statistics.fmean(s[m] for s in ok), 4) if ok else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="eval prompts: id, split, prompt")
    ap.add_argument("--refs", required=True, help="held-out references: id, reference (never given to the models)")
    ap.add_argument("--model", action="append", required=True, metavar="NAME=outputs.jsonl")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired difference B minus A")
    ap.add_argument("--include-reference", action="store_true", help="also score the real tweets as a ceiling")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prompts = {r["id"]: r for r in rj(a.prompts)}
    refs = {r["id"]: r["reference"] for r in rj(a.refs)}
    sources = [(n, rj(p)) for n, p in (s.split("=", 1) for s in a.model)]
    evaluate(prompts, refs, sources, a.out, compare=a.compare, include_reference=a.include_reference, prompts_file=a.prompts)


def evaluate(prompts, refs, sources, out, compare=None, include_reference=True, prompts_file=None, scorer=None):
    """sources: list of (model name, list of {"id", "output"} rows). Writes summary.json and per_output.jsonl to out."""
    S = scorer or Scorer()
    results, summary = {}, {"prompts_file": prompts_file, "n_prompts": len(prompts), "models": {}}
    sources = list(sources)
    if include_reference:
        sources.append((REF_NAME, [{"id": i, "output": refs[i]} for i in prompts]))
    for name, rows in sources:
        rows = [r for r in rows if r["id"] in prompts]
        missing = len(prompts) - len({r["id"] for r in rows})
        results[name] = S.score(rows, prompts, refs)
        summary["models"][name] = {**summarize(results[name]), "missing_outputs": missing}
        print(name, json.dumps(summary["models"][name]))
    if compare:
        A, B = ({s["id"]: s for s in results[x]} for x in compare)
        shared = sorted(set(A) & set(B))
        comp = {"direction": f"{compare[1]} minus {compare[0]} (positive = {compare[1]} higher)", "n_pairs": len(shared)}
        for m in METRICS:
            comp[m] = summarize_paired([B[i][m] - A[i][m] for i in shared], shared)
        both_ok = [i for i in shared if A[i]["eligible"] and B[i]["eligible"]]
        comp["p_musk_style_eligible_both"] = summarize_paired([B[i]["p_musk_style"] - A[i]["p_musk_style"] for i in both_ok], both_ok)
        summary["paired"] = comp
        print(json.dumps({k: (v if not isinstance(v, dict) else {x: v.get(x) for x in ("mean_diff", "ci_low", "ci_high", "p_value")}) for k, v in comp.items()}, indent=1))
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with open(out / "per_output.jsonl", "w", encoding="utf-8") as h:
        for name, sc in results.items():
            for s in sc:
                h.write(json.dumps({"model": name, **s}, ensure_ascii=False) + "\n")
    return summary, results


REF_NAME = "REFERENCE_real_tweets"


if __name__ == "__main__":
    main()
