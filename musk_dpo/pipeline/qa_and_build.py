"""Tasks 4 and 6: check every generated brief, title and rejected candidate, pick the best rejected answer per tweet,
and write the pilot DPO files, the quarantine file and the QC report. CPU is enough (a few minutes for 300 tweets).

Checks (a pair must pass all hard checks; soft checks are reported):
  deterministic   empty/copy, numbers kept and none added, names/@handles/$tickers kept, length ratio, near-copy
                  (no style signal), meta text ("Here is..."), emoji/hashtag left in a "neutral" rewrite
  semantic        embedding similarity; NLI both directions (meaning kept AND no contradiction: similarity alone
                  cannot see a flipped opinion); sentiment shift (Twitter-RoBERTa)
  style           distance to Musk's own TRAIN tweets on tweet-style features: the chosen tweet must be closer to
                  him than the rejected one (style gap > 0)
  LLM             Qwen's verdicts from the notebook (meaning, added/dropped facts, stance and strength, sentiment,
                  fluency); unparsed answers quarantine the pair
  prompt          brief: not UNCLEAR, Qwen says faithful/standalone, no 5+ word run copied from the tweet (apart from
                  names and numbers), on topic; title: short and not a copy
Combinations (task 6): prompt in {brief, title} x rejected in {neutral paraphrase (best of N), base model from the same
prompt}. Generated (base) negatives are not content-matched by design, so they get the relaxed rule set.

    python -X utf8 qa_and_build.py --gen ../smoke/generations.jsonl --labeled ../data/labeled_posts.jsonl \
        --splits ../data/split_manifest.jsonl --out ../pilot_out
"""
import argparse
import collections
import difflib
import hashlib
import html
import json
import pathlib
import random
import re
import statistics
import time

WORD = re.compile(r"[A-Za-z0-9']+")
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F000-\U0001F2FF]")
NUMWORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
            "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "hundred": "100", "thousand": "1000",
            "million": "1000000", "billion": "1000000000", "half": "0.5", "dozen": "12", "first": "1", "second": "2", "third": "3"}
META = re.compile(r"^(here is|here's|sure|rewrite|i (have )?rewritten|note:|as an ai)|(\bthis rewrite\b|\boriginal post\b)", re.I)
STOP_CAPS = {"I", "I'm", "I've", "I'll", "I'd", "The", "A", "An", "And", "But", "Or", "So", "If", "It", "It's", "This", "That",
             "We", "We're", "You", "He", "She", "They", "My", "Our", "Your", "Just", "Not", "No", "Yes", "Now", "Then", "What",
             "Why", "How", "When", "Where", "Who", "Is", "Are", "Was", "Will", "Can", "Do", "Does", "Did", "Please", "Also",
             "Very", "Some", "All", "Any", "Most", "One", "Today", "Tomorrow", "Yesterday", "Even", "There", "These", "Those", "In",
             "On", "At", "For", "To", "Of", "With", "As", "Be", "Being", "Here", "Thanks", "Thank", "Wow", "Great", "Good"}


# ----------------------------------------------------------------------------------------------- deterministic

def words(t):
    return WORD.findall(t or "")


def numbers(t):
    t = (t or "").lower().replace(",", "")
    found = set(re.findall(r"\d+(?:\.\d+)?", t))
    for w, d in NUMWORDS.items():
        if re.search(rf"\b{w}\b", t):
            found.add(d)
    return found


def entities(t):
    t = html.unescape(t or "")
    ents = {m.lower() for m in re.findall(r"[@$#]\w+", t)}
    for sent in re.split(r"(?<=[.!?])\s+|\n", t):
        toks = re.findall(r"[A-Za-z][A-Za-z0-9'\-\.]*", sent)
        for i, w in enumerate(toks):
            w2 = w.strip(".'")
            if not w2 or w2 in STOP_CAPS:
                continue
            if (w2[0].isupper() and i > 0) or (sum(c.isupper() for c in w2) >= 2):     # proper noun or ACRONYM
                ents.add(w2.lower())
    return ents


def longest_common_run(a, b):
    wa, wb = [w.lower() for w in words(a)], [w.lower() for w in words(b)]
    sm = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
    m = sm.find_longest_match(0, len(wa), 0, len(wb))
    return wa[m.a:m.a + m.size]


def det_checks(tweet, cand, kind):
    """kind = 'para' (content-matched) or 'base' (generated from the prompt only)."""
    fails, notes = [], {}
    if not cand or not cand.strip():
        return ["empty"], notes
    nt, nc = max(1, len(words(tweet))), len(words(cand))
    notes["len_ratio"] = round(nc / nt, 2)
    nt_norm = " ".join(w.lower() for w in words(tweet))
    nc_norm = " ".join(w.lower() for w in words(cand))
    notes["char_similarity"] = round(difflib.SequenceMatcher(None, nt_norm, nc_norm).ratio(), 3)
    if nt_norm == nc_norm:
        fails.append("identical_to_tweet")
    if META.search(cand.strip()):
        fails.append("meta_text")
    if kind == "para":
        miss_n = numbers(tweet) - numbers(cand)
        add_n = numbers(cand) - numbers(tweet)
        if miss_n:
            fails.append("number_missing")
        if add_n:
            fails.append("number_added")
        et, ec = entities(tweet), entities(cand)
        missing = {e for e in et if e not in ec and e not in nc_norm}
        notes["entities_missing"] = sorted(missing)
        if et and len(missing) / len(et) > 0.34:
            fails.append("entities_missing")
        lo, hi = (0.6, 1.7) if nt >= 10 else (0.5, 2.2)
        if not lo <= nc / nt <= hi and abs(nc - nt) > 6:
            fails.append("length_imbalance")
        if notes["char_similarity"] >= 0.9:
            fails.append("near_copy_no_style_change")
        if EMOJI.search(cand) or re.search(r"(^|\s)#\w", cand):
            fails.append("emoji_or_hashtag_in_neutral")
    else:
        if not 0.4 <= nc / nt <= 3.0 and abs(nc - nt) > 10:
            fails.append("length_imbalance")
        if notes["char_similarity"] >= 0.9:
            fails.append("near_copy_no_style_change")
    return fails, notes


# ----------------------------------------------------------------------------------------------- style profile

STYLE_FEATURES = ("words", "words_per_sentence", "avg_word_len", "lower_start", "ends_without_punct", "excl_per_100w",
                  "q_per_100w", "emoji_per_100w", "contractions_per_100w", "first_person_per_100w", "caps_words_per_100w",
                  "commas_per_100w", "ampersand_per_100w", "type_token_ratio", "formal_words_per_100w")
FORMAL = re.compile(r"\b(therefore|however|furthermore|additionally|currently|approximately|significant(ly)?|regarding|"
                    r"individuals|utilize|ensure|implement(ed|ing)?|facilitate|demonstrate[sd]?|consequently|moreover|"
                    r"anticipate[sd]?|subsequently|numerous|commence[sd]?|endeavou?r)\b", re.I)


def style_feats(t):
    t = html.unescape(t or "")
    w = words(t)
    n = max(1, len(w))
    sents = [s for s in re.split(r"[.!?]+|\n", t) if s.strip()]
    return {
        "words": len(w), "words_per_sentence": n / max(1, len(sents)), "avg_word_len": sum(map(len, w)) / n,
        "lower_start": float(bool(t.strip()) and t.strip()[0].islower()),
        "ends_without_punct": float(bool(t.strip()) and t.strip()[-1] not in ".!?\"'”)"),
        "excl_per_100w": 100 * t.count("!") / n, "q_per_100w": 100 * t.count("?") / n,
        "emoji_per_100w": 100 * len(EMOJI.findall(t)) / n,
        "contractions_per_100w": 100 * len(re.findall(r"\b\w+['’]\w+\b", t)) / n,
        "first_person_per_100w": 100 * len(re.findall(r"\b(I|me|my|we|our|us)\b", t)) / n,
        "caps_words_per_100w": 100 * sum(1 for x in w if len(x) > 1 and x.isupper()) / n,
        "commas_per_100w": 100 * t.count(",") / n, "ampersand_per_100w": 100 * t.count("&") / n,
        "type_token_ratio": len({x.lower() for x in w}) / n, "formal_words_per_100w": 100 * len(FORMAL.findall(t)) / n,
    }


# Author markers that a neutral rewrite should remove. Counted per text; "plainer" = fewer markers.
SLANG = re.compile(r"\b(lmk|irl|lol|lmao|tbh|imo|imho|af|ya|y'all|gonna|wanna|gotta|kinda|sorta|btw|fyi|w/|w/o|ok|yeah|yup|nope|"
                   r"haha|omg|wtf|dude|lit|epic|insane|insanely|awesome|sick|crazy)\b", re.I)


def style_markers(t):
    t = html.unescape(t or "").strip()
    if not t:
        return 0
    w = words(t)
    return (t.count("&") + len(EMOJI.findall(t)) + t.count("!") + len(SLANG.findall(t)) + t.count("…") + t.count("...")
            + t.count("~") + sum(1 for x in w if len(x) > 2 and x.isupper())
            + int(t[0].islower()) + int(t[-1] not in ".!?\"'”)")
            + len(re.findall(r"\b\w+['’](ll|re|ve|d|s|t|m)\b", t)) // 2)


def build_profile(texts):
    cols = {f: [style_feats(t)[f] for t in texts] for f in STYLE_FEATURES}
    return {f: (statistics.fmean(v), statistics.pstdev(v) or 1.0) for f, v in cols.items()}


def style_distance(t, prof):
    f = style_feats(t)
    return statistics.fmean(abs(f[k] - m) / s for k, (m, s) in prof.items())


# ----------------------------------------------------------------------------------------------- models

class Models:
    def __init__(self):
        from sentence_transformers import CrossEncoder, SentenceTransformer
        from transformers import pipeline
        self.emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        self.nli = CrossEncoder("cross-encoder/nli-deberta-v3-base", device="cpu")
        self.nli_labels = [self.nli.model.config.id2label[i].lower() for i in range(len(self.nli.model.config.id2label))]
        self.sent = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", device=-1, top_k=None)

    def similarity(self, a, b):
        import numpy as np
        ea, eb = self.emb.encode(a, normalize_embeddings=True), self.emb.encode(b, normalize_embeddings=True)
        return (ea * eb).sum(axis=1).tolist() if isinstance(a, list) else float(np.dot(ea, eb))

    def nli_probs(self, pairs):
        import numpy as np
        logits = self.nli.predict(pairs, apply_softmax=True)
        return [dict(zip(self.nli_labels, map(float, row))) for row in np.atleast_2d(logits)]

    def sentiment(self, texts):
        out = []
        for res in self.sent(texts, truncation=True):
            d = {r["label"].lower(): r["score"] for r in res}
            out.append(d.get("positive", 0) - d.get("negative", 0))
        return out


# ----------------------------------------------------------------------------------------------- main

def judge_fails(j, kind):
    if not j or j.get("parsed") is None:
        return ["judge_unparsed"]
    p, f = j["parsed"], []
    if kind == "para":
        if p.get("same_meaning") is False: f.append("judge_meaning_changed")
        if p.get("b_adds_facts") is True: f.append("judge_added_facts")
        if p.get("b_drops_facts") is True: f.append("judge_dropped_facts")
        if p.get("same_stance") is False: f.append("judge_stance_changed")
        if str(p.get("stance_strength", "same")).lower() != "same": f.append(f"judge_stance_{str(p.get('stance_strength')).lower()}")
        if p.get("same_sentiment") is False: f.append("judge_sentiment_changed")
    if p.get("b_is_fluent_and_coherent") is False: f.append("judge_not_fluent")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--manifest", default=None, help="notebook manifest.json (for cost and speed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=298)
    a = ap.parse_args()
    t0 = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gens = [json.loads(l) for l in open(a.gen, encoding="utf-8")]
    for g in gens:                                # older single-brief files: same shape as the two-brief notebook output
        if "briefs" not in g:
            g["briefs"] = [{"k": 1, "brief": g.get("brief", ""), "unclear": g.get("brief_unclear", False),
                            "prompt": g.get("prompt_brief", ""), "base": g.get("base_brief")}]
            j = g.get("judge") or {}
            if "brief" in j: j["brief_1"] = j.pop("brief")
            if "base_brief" in j: j["base_brief_1"] = j.pop("base_brief")
    split = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(a.splits, encoding="utf-8")}
    assert all(split.get(g["id"]) == "train" for g in gens), "generations must be train-split tweets only"
    pilot_ids = {g["id"] for g in gens}
    ref = [html.unescape(r["text"]) for r in map(json.loads, open(a.labeled, encoding="utf-8"))
           if split.get(r["id"]) == "train" and r["tier"] == "A_eligible" and r["id"] not in pilot_ids]
    profile_in_sample = not ref                   # the full run uses every train tweet: no held-aside ones are left
    if profile_in_sample:
        ref = [html.unescape(r["text"]) for r in map(json.loads, open(a.labeled, encoding="utf-8"))
               if split.get(r["id"]) == "train" and r["tier"] == "A_eligible"]
        print("note: Musk style profile built in-sample (all train tweets); it is reported only, never used to filter")
    prof = build_profile(ref)
    M = Models()

    # gather all (tweet, candidate) pairs
    pairs = []                                    # dicts
    for g in gens:
        for k, p in enumerate(g.get("paraphrases") or [], start=1):
            pairs.append({"id": g["id"], "cand": f"para_{k}", "kind": "para", "text": p})
        for b in g["briefs"]:
            if b.get("base"):
                pairs.append({"id": g["id"], "cand": f"base_brief_{b['k']}", "kind": "base", "text": b["base"]})
        if g.get("base_title"):
            pairs.append({"id": g["id"], "cand": "base_title", "kind": "base", "text": g["base_title"]})
    G = {g["id"]: g for g in gens}
    tw = [G[p["id"]]["text"] for p in pairs]
    cd = [p["text"] or "" for p in pairs]
    sims = M.similarity(tw, cd)
    fwd = M.nli_probs(list(zip(tw, cd)))
    bwd = M.nli_probs(list(zip(cd, tw)))
    s_tw = dict(zip([g["id"] for g in gens], M.sentiment([g["text"] for g in gens])))
    s_cd = M.sentiment(cd)
    d_tw = {g["id"]: style_distance(g["text"], prof) for g in gens}
    for p, sim, f, b, sc in zip(pairs, sims, fwd, bwd, s_cd):
        g = G[p["id"]]
        fails, notes = det_checks(g["text"], p["text"], p["kind"])
        p["similarity"] = round(sim, 3)
        p["entail_min"] = round(min(f.get("entailment", 0), b.get("entailment", 0)), 3)
        p["entail_max"] = round(max(f.get("entailment", 0), b.get("entailment", 0)), 3)
        p["contradiction_max"] = round(max(f.get("contradiction", 0), b.get("contradiction", 0)), 3)
        p["sentiment_shift"] = round(sc - s_tw[p["id"]], 3)
        p["style_gap"] = round(style_distance(p["text"], prof) - d_tw[p["id"]], 3)    # > 0: tweet is closer to Musk
        if p["kind"] == "para":
            if sim < 0.70: fails.append("low_similarity")
            if p["entail_max"] < 0.5: fails.append("meaning_not_entailed")
            if p["contradiction_max"] > 0.3: fails.append("contradiction")
            if abs(p["sentiment_shift"]) > 0.6 or (s_tw[p["id"]] * sc < 0 and abs(p["sentiment_shift"]) > 0.4): fails.append("sentiment_shift")
        else:
            if sim < 0.45: fails.append("off_topic")
            if p["contradiction_max"] > 0.5: fails.append("contradiction")
        # Style: the rejected answer must be plainer than the tweet. Marker count drop, or (no markers to drop) the judge
        # says B is plainer, and in every case not a near-copy (checked above). The profile distance is reported only.
        p["markers_tweet"], p["markers_rejected"] = style_markers(g["text"]), style_markers(p["text"])
        jp = ((g.get("judge") or {}).get(p["cand"]) or {}).get("parsed") or {}
        p["judge_plainer"] = jp.get("b_is_plainer_than_a")
        plainer = p["markers_rejected"] < p["markers_tweet"] or (p["markers_rejected"] <= p["markers_tweet"] and p["judge_plainer"] is True)
        if not plainer:
            fails.append("not_plainer_than_tweet")
        # LLM flags: a judge flag about meaning only rejects the pair when NLI or the number/name checks back it up.
        jf = judge_fails((g.get("judge") or {}).get(p["cand"]), p["kind"])
        corroborated = p["entail_min"] < 0.6 or any(f in fails for f in ("number_missing", "number_added", "entities_missing", "contradiction"))
        hard_j = [f for f in jf if f in ("judge_unparsed", "judge_not_fluent") or corroborated]
        p["judge_flags_uncorroborated"] = [f for f in jf if f not in hard_j]
        fails += hard_j
        p["fails"] = fails
        p.update(notes)

    # prompt checks
    all_briefs = [(g, b) for g in gens for b in g["briefs"]]
    bsims = M.similarity([g["text"] for g, _ in all_briefs], [b.get("brief") or "-" for _, b in all_briefs])
    for (g, b), sim in zip(all_briefs, bsims):
        bf = []
        if b.get("unclear"): bf.append("brief_unclear")
        elif not b.get("brief"): bf.append("brief_empty")
        else:
            nb = len(words(b["brief"]))
            if not 8 <= nb <= 90: bf.append("brief_length")
            run = [w for w in longest_common_run(b["brief"], g["text"]) if not w.isdigit() and w not in entities(g["text"])]
            b["copied_run"] = len(run)
            if len(run) >= 5: bf.append("brief_copies_wording")
            if re.search(r"(using|use) the (phrase|word)s?\b", b["brief"], re.I): bf.append("brief_copies_wording")
            b["similarity"] = round(sim, 3)
            if sim < 0.45: bf.append("brief_off_topic")
            jp = ((g.get("judge") or {}).get(f"brief_{b['k']}") or {}).get("parsed")
            if jp is None: bf.append("brief_judge_unparsed")
            else:
                if jp.get("covers_main_content") is False: bf.append("brief_misses_content")
                if jp.get("adds_information_not_in_post") is True: bf.append("brief_adds_information")
                if jp.get("keeps_stance_and_strength") is False: bf.append("brief_changes_stance")
                if jp.get("standalone_for_a_writer") is False: bf.append("brief_not_standalone")
        b["fails"] = sorted(set(bf))
    for g in gens:                                # keep the best brief: passing first, then the least copied wording
        best = min(g["briefs"], key=lambda b: (len(b["fails"]), b.get("copied_run", 99)))
        g["brief_best_k"], g["brief"], g["prompt_brief"], g["brief_fails"] = best["k"], best.get("brief"), best.get("prompt"), best["fails"]
        tf = []
        nt = len(words(g.get("title") or ""))
        if not 2 <= nt <= 12: tf.append("title_length")
        if g.get("title") and len(longest_common_run(g["title"], g["text"])) >= 5: tf.append("title_copies_wording")
        g["title_fails"] = tf

    # combinations
    by_id = collections.defaultdict(list)
    for p in pairs:
        by_id[p["id"]].append(p)
    combos = {("brief", "paraphrase"): [], ("brief", "base"): [], ("title", "paraphrase"): [], ("title", "base"): []}
    quarantine = []
    for g in gens:
        cands = by_id[g["id"]]
        paras_ok = sorted([p for p in cands if p["kind"] == "para" and not p["fails"]],
                          key=lambda p: (abs(p["len_ratio"] - 1) * 3 - (p["markers_tweet"] - p["markers_rejected"]) - 2 * p["entail_min"], p["char_similarity"]))
        for ptype in ("brief", "title"):
            pfails = g["brief_fails"] if ptype == "brief" else g["title_fails"]
            prompt = g.get("prompt_brief") if ptype == "brief" else g.get("prompt_title")
            for rtype in ("paraphrase", "base"):
                if rtype == "paraphrase":
                    best = paras_ok[0] if paras_ok else None
                    cand_fails = sorted({f for p in cands if p["kind"] == "para" for f in p["fails"]}) if not best else []
                else:
                    name = f"base_brief_{g['brief_best_k']}" if ptype == "brief" else "base_title"
                    best = next((p for p in cands if p["cand"] == name and not p["fails"]), None)
                    bp = next((p for p in cands if p["cand"] == name), None)
                    cand_fails = (bp["fails"] if bp else ["missing"]) if not best else []
                reasons = list(pfails) + list(cand_fails)
                rec = {"id": g["id"], "prompt_type": ptype, "rejected_type": rtype}
                if best and not pfails and prompt:
                    combos[(ptype, rtype)].append({
                        **rec, "split": "train", "prompt": prompt, "chosen": g["text"], "rejected": best["text"],
                        "rejected_candidate": best["cand"],
                        "qa": {k: best.get(k) for k in ("similarity", "entail_min", "entail_max", "contradiction_max", "sentiment_shift",
                                                        "style_gap", "len_ratio", "char_similarity", "markers_tweet", "markers_rejected", "judge_plainer")},
                        "tweet_meta": {k: g.get(k) for k in ("created_at", "n_words", "topic", "length_bucket", "era")},
                    })
                else:
                    quarantine.append({**rec, "reasons": reasons or ["no_prompt"], "tweet": g["text"],
                                       "prompt": prompt, "candidates": [{k: p.get(k) for k in ("cand", "text", "fails", "similarity", "entail_min", "style_gap")}
                                                                       for p in cands if (p["kind"] == "para") == (rtype == "paraphrase")]})

    for (ptype, rtype), rows in combos.items():
        with open(out / f"dpo_pilot_{ptype}_{rtype}.jsonl", "w", encoding="utf-8") as h:
            for r in rows:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "quarantine.jsonl", "w", encoding="utf-8") as h:
        for r in quarantine:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "candidate_checks.jsonl", "w", encoding="utf-8") as h:
        for p in pairs:
            h.write(json.dumps(p, ensure_ascii=False) + "\n")

    # report numbers
    n = len(gens)
    para = [p for p in pairs if p["kind"] == "para"]
    rep = {
        "n_tweets": n, "runtime_seconds_qa": round(time.time() - t0, 1),
        "style_reference_posts": len(ref),
        "acceptance": {f"{pt}+{rt}": {"accepted": len(v), "rate": round(len(v) / n, 3),
                                      "mean_style_gap": round(statistics.fmean([r["qa"]["style_gap"] for r in v]), 3) if v else None,
                                      "mean_markers_removed": round(statistics.fmean([r["qa"]["markers_tweet"] - r["qa"]["markers_rejected"] for r in v]), 2) if v else None,
                                      "mean_entail_min": round(statistics.fmean([r["qa"]["entail_min"] for r in v]), 3) if v else None,
                                      "mean_similarity": round(statistics.fmean([r["qa"]["similarity"] for r in v]), 3) if v else None}
                       for (pt, rt), v in combos.items()},
        "length_ratio_rejected_over_chosen": {f"{pt}+{rt}": {"mean": round(statistics.fmean([r["qa"]["len_ratio"] for r in v]), 3) if v else None,
                                                            "share_rejected_longer_5pct": round(sum(r["qa"]["len_ratio"] > 1.05 for r in v) / len(v), 3) if v else None}
                                              for (pt, rt), v in combos.items()},
        "brief": {"candidates": len(all_briefs), "candidates_passed": sum(not b["fails"] for _, b in all_briefs),
                  "unclear": sum(bool(b.get("unclear")) for _, b in all_briefs),
                  "tweets_with_a_passing_brief": sum(not g["brief_fails"] for g in gens),
                  "fail_reasons_all_candidates": dict(collections.Counter(f for _, b in all_briefs for f in b["fails"]).most_common())},
        "title": {"passed": sum(not g["title_fails"] for g in gens),
                  "fail_reasons": dict(collections.Counter(f for g in gens for f in g["title_fails"]).most_common())},
        "paraphrase_candidates": {"total": len(para), "passed": sum(not p["fails"] for p in para),
                                  "tweets_with_at_least_one_passing": sum(any(not p["fails"] for p in by_id[g["id"]] if p["kind"] == "para") for g in gens),
                                  "fail_reasons": dict(collections.Counter(f for p in para for f in p["fails"]).most_common())},
        "base_candidates": {name: {"total": sum(p["cand"] == name for p in pairs), "passed": sum(p["cand"] == name and not p["fails"] for p in pairs),
                                   "fail_reasons": dict(collections.Counter(f for p in pairs if p["cand"] == name for f in p["fails"]).most_common())}
                            for name in ("base_brief_1", "base_brief_2", "base_title")},
        "judge_flags_not_backed_by_nli_or_checks": dict(collections.Counter(f for p in para for f in p.get("judge_flags_uncorroborated", [])).most_common()),
        "musk_profile_gap_reported_only": {"paraphrase_mean": round(statistics.fmean([p["style_gap"] for p in para]), 3) if para else None,
                                           "share_positive": round(sum(p["style_gap"] > 0 for p in para) / max(1, len(para)), 3)},
        "judge_vs_nli_on_paraphrases": {
            "both_ok": sum(1 for p in para if p["entail_max"] >= 0.5 and not any(f.startswith("judge_meaning") for f in p["fails"])),
            "nli_ok_judge_says_meaning_changed": sum(1 for p in para if p["entail_max"] >= 0.5 and "judge_meaning_changed" in p["fails"]),
            "judge_ok_nli_not_entailed": sum(1 for p in para if p["entail_max"] < 0.5 and "judge_meaning_changed" not in p["fails"] and "judge_unparsed" not in p["fails"]),
        },
        "by_length_bucket_brief+paraphrase": {b: {"tweets": sum(g.get("length_bucket") == b for g in gens),
                                                  "accepted": sum(r["tweet_meta"]["length_bucket"] == b for r in combos[("brief", "paraphrase")])}
                                              for b in sorted({g.get("length_bucket") for g in gens})},
    }
    if a.manifest:
        man = json.loads(pathlib.Path(a.manifest).read_text(encoding="utf-8"))
        rep["generation"] = {"generator": man.get("generator"), "judge": man.get("judge"), "gpu": man.get("gpu"), "cost_by_kind": man.get("cost_by_kind")}
    (out / "qc_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # manual inspection sample (task 6): accepted and quarantined, side by side
    rng = random.Random(a.seed)
    acc = combos[("brief", "paraphrase")]
    lines = ["# Manual inspection sample\n", "Accepted pairs (brief + neutral paraphrase):\n"]
    for r in rng.sample(acc, min(15, len(acc))):
        lines += [f"## {r['id']}  (style gap {r['qa']['style_gap']}, entail {r['qa']['entail_min']})",
                  f"- **Prompt:** {r['prompt']}", f"- **Chosen (his tweet):** {r['chosen']}", f"- **Rejected:** {r['rejected']}",
                  "- Your verdict: [ ] good pair  [ ] meaning changed  [ ] too similar  [ ] other: ____\n"]
    q = [x for x in quarantine if x["prompt_type"] == "brief" and x["rejected_type"] == "paraphrase"]
    lines.append("\nQuarantined (brief + neutral paraphrase):\n")
    for r in rng.sample(q, min(10, len(q))):
        lines += [f"## {r['id']}  reasons: {', '.join(r['reasons'])}", f"- **Tweet:** {r['tweet']}", f"- **Prompt:** {r['prompt']}"]
        lines += [f"- {c['cand']}: {c['text']}  -> {', '.join(c['fails']) or 'ok'}" for c in r["candidates"]] + [""]
    (out / "inspection_sample.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
