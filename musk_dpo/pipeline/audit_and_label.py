"""Task 1: audit the Kaggle Elon Musk corpus and write a LABELED copy. The raw CSV is never modified.

Every post keeps its original text and gets labels (type, links, context dependence, promo, jokes, duplicates,
threads) plus an eligibility tier. Nothing is deleted: ambiguous posts are labeled, not dropped.

    python -I -X utf8 audit_and_label.py --raw ../raw/kaggle_dadalyndell/all_musk_posts.csv \
        --quotes ../raw/kaggle_dadalyndell/musk_quote_tweets.csv --out ../data
"""
import argparse
import collections
import hashlib
import html
import json
import pathlib
import re
import statistics

import pandas as pd

LINK = re.compile(r"https?://\S+")
MENTION = re.compile(r"@\w+")
WORD = re.compile(r"[A-Za-z0-9']+")
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F000-\U0001F2FF]")
DEICTIC_START = re.compile(r"^(this|that|these|those|exactly|yes|yeah|yup|no|nope|true|false|wow|haha|lol|indeed|agreed|"
                           r"same|interesting|great|good|nice|cool|thanks|thank you|absolutely|definitely|correct|"
                           r"accurate|concerning|ok|okay|sure|hmm|oh|ah|so true|right)\b", re.I)
REFERS_OUT = re.compile(r"\b(this|that|these|those|he|she|they|him|her|them|it)\b", re.I)
JOKE = re.compile(r"(🤣|😂|😆|😅|lol\b|lmao|haha|hehe|\bjk\b|💯|🔥)", re.I)
PROMO = re.compile(r"(order (now|yours|today)|pre-?order|available (now|today|for order)|now available|on sale|"
                   r"buy (now|it|one)|tesla\.com/|giveaway|subscribe|sign up|tune in|watch (the )?(live|launch)|"
                   r"livestream|webcast|tickets|merch|discount|promo code|join us)", re.I)
NUMBER = re.compile(r"\d")
# Whole post is a quotation of someone else (starts and ends with quote marks): not his own wording.
QUOTED_SPEECH = re.compile(r'^\s*["“].{20,}["”]\s*(-\s*\S.*)?$', re.S)


def norm(text: str) -> str:
    t = html.unescape(text or "")
    t = LINK.sub(" ", t)
    t = MENTION.sub(" ", t)
    return " ".join(t.lower().split())


def loose(text: str) -> str:
    """For near-duplicates: letters only, so punctuation, emoji and number changes collapse together."""
    return " ".join(re.sub(r"[^a-z ]+", " ", norm(text)).split())


def flag(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "1.0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--quotes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw_path, out = pathlib.Path(a.raw), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    quotes_sha = hashlib.sha256(pathlib.Path(a.quotes).read_bytes()).hexdigest()

    df = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    quotes = pd.read_csv(a.quotes, dtype=str, keep_default_na=False)
    quoted_text = dict(zip(quotes["musk_tweet_id"], quotes["orig_tweet_text"]))

    rows = []
    for r in df.to_dict("records"):
        text = r.get("fullText", "")
        clean = html.unescape(text)
        body = " ".join(MENTION.sub(" ", LINK.sub(" ", clean)).split())
        words = WORD.findall(body)
        n_words = len(words)
        has_flags = any(r.get(k) for k in ("isReply", "isRetweet", "isQuote"))
        is_retweet = flag(r.get("isRetweet")) or clean.startswith("RT @")
        is_reply = flag(r.get("isReply")) or bool(r.get("inReplyToId")) or clean.lstrip().startswith("@")
        self_reply = is_reply and r.get("inReplyToUsername", "").lower() == "elonmusk"
        is_quote = flag(r.get("isQuote")) or bool(r.get("quoteId")) or r.get("id") in quoted_text
        has_link = bool(LINK.search(clean))
        link_only = has_link and n_words == 0
        letters = sum(c.isalpha() for c in body)
        ascii_letters = sum(c.isascii() and c.isalpha() for c in body)
        english_like = letters == 0 or ascii_letters / letters > 0.9
        emoji_only = n_words == 0 and bool(EMOJI.search(clean))
        short = n_words < 6
        deictic = bool(DEICTIC_START.match(body)) and n_words <= 8
        refers_out = bool(REFERS_OUT.search(body)) and (has_link or is_quote or is_reply) and n_words <= 15
        media_dependent = has_link and n_words <= 8
        quoted_speech = bool(QUOTED_SPEECH.match(LINK.sub("", clean).strip()))
        if is_retweet:
            kind = "retweet"
        elif is_reply and not self_reply:
            kind = "reply"
        elif self_reply:
            kind = "self_thread"
        elif is_quote:
            kind = "quote"
        else:
            kind = "original"
        context_dependent = kind in ("reply", "quote") or deictic or refers_out or media_dependent or link_only
        rows.append({
            "id": r.get("id"), "created_at": r.get("createdAt"), "url": r.get("url"), "text": text,
            "kind": kind, "flags_present": has_flags, "conversation_id": r.get("conversationId") or None,
            "in_reply_to": r.get("inReplyToUsername") or None,
            "n_chars": len(clean), "n_words": n_words,
            "has_link": has_link, "link_only": link_only, "has_mention": bool(MENTION.search(clean)),
            "has_number": bool(NUMBER.search(body)), "has_emoji": bool(EMOJI.search(clean)),
            "emoji_only": emoji_only, "short": short, "english_like": english_like,
            "deictic": deictic, "refers_outside": refers_out, "media_dependent": media_dependent,
            "context_dependent": context_dependent,
            "joke_or_meme_cue": bool(JOKE.search(clean)), "promotional": bool(PROMO.search(clean)),
            "quoted_text_available": r.get("id") in quoted_text, "quoted_speech": quoted_speech,
            "norm": norm(text), "loose": loose(text),
        })

    # duplicates: exact on normalized text, near on the letters-only form; first post (by time) is canonical
    rows.sort(key=lambda x: (x["created_at"] or "", x["id"] or ""))
    for key in ("norm", "loose"):
        first = {}
        for x in rows:
            k = x[key]
            if len(k.split()) < 4:
                continue
            first.setdefault(k, x["id"])
        for x in rows:
            k = x[key]
            x[f"dup_{'exact' if key == 'norm' else 'near'}_of"] = (first.get(k) if len(k.split()) >= 4 and first.get(k) != x["id"] else None)
    # group id for leakage-safe splitting: same loose text -> same group; same self-thread conversation -> same group
    for x in rows:
        base = x["loose"] if len(x["loose"].split()) >= 4 else f"id:{x['id']}"
        x["dup_group"] = hashlib.sha1(base.encode()).hexdigest()[:16]
        x["thread_group"] = x["conversation_id"] if x["kind"] == "self_thread" and x["conversation_id"] else None

    for x in rows:
        reasons = []
        if x["kind"] == "retweet":
            reasons.append("retweet")
        if x["kind"] in ("reply", "quote"):
            reasons.append(x["kind"])
        if x["kind"] == "self_thread":
            reasons.append("thread_part")
        if x["link_only"] or x["emoji_only"] or x["n_words"] == 0:
            reasons.append("no_text")
        elif x["short"]:
            reasons.append("too_short")
        if x["has_link"]:
            reasons.append("has_link")
        if x["deictic"] or x["refers_outside"] or x["media_dependent"]:
            reasons.append("context_dependent")
        if x["promotional"]:
            reasons.append("promotional")
        if x["quoted_speech"]:
            reasons.append("quotes_someone_else")
        if not x["english_like"]:
            reasons.append("not_english")
        if x["dup_exact_of"] or x["dup_near_of"]:
            reasons.append("duplicate")
        hard = {"retweet", "no_text", "not_english", "duplicate"}
        if not reasons:
            tier = "A_eligible"          # original, self-contained, no link, 6+ words: use for the pilot
        elif not (set(reasons) & hard) and set(reasons) <= {"has_link", "promotional", "thread_part", "quote", "too_short", "context_dependent", "quotes_someone_else"}:
            tier = "B_ambiguous"         # labeled, kept, not used in the first pilot
        else:
            tier = "C_excluded"
        x["exclude_reasons"] = reasons
        x["tier"] = tier

    with open(out / "labeled_posts.jsonl", "w", encoding="utf-8") as h:
        for x in rows:
            h.write(json.dumps({k: v for k, v in x.items() if k not in ("norm", "loose")}, ensure_ascii=False) + "\n")

    def pct(vals, ps=(10, 25, 50, 75, 90, 99)):
        vals = sorted(vals)
        return {p: vals[min(len(vals) - 1, int(len(vals) * p / 100))] for p in ps} if vals else {}

    years = collections.Counter((x["created_at"] or "")[:4] for x in rows)
    A = [x for x in rows if x["tier"] == "A_eligible"]
    stats = {
        "raw_file": raw_path.name, "raw_sha256": raw_sha, "quotes_file": pathlib.Path(a.quotes).name, "quotes_sha256": quotes_sha,
        "n_records": len(rows), "n_quote_records": len(quotes),
        "date_min": min(x["created_at"] for x in rows if x["created_at"]), "date_max": max(x["created_at"] for x in rows if x["created_at"]),
        "posts_per_year": dict(sorted(years.items())),
        "rows_with_type_flags": sum(x["flags_present"] for x in rows),
        "kind": dict(collections.Counter(x["kind"] for x in rows)),
        "words_percentiles_all": pct([x["n_words"] for x in rows]),
        "words_percentiles_original": pct([x["n_words"] for x in rows if x["kind"] == "original"]),
        "words_percentiles_tierA": pct([x["n_words"] for x in A]),
        "has_link": sum(x["has_link"] for x in rows), "link_only": sum(x["link_only"] for x in rows),
        "emoji_only": sum(x["emoji_only"] for x in rows), "short_under_6_words": sum(x["short"] for x in rows),
        "context_dependent": sum(x["context_dependent"] for x in rows),
        "promotional": sum(x["promotional"] for x in rows), "quotes_someone_else": sum(x["quoted_speech"] for x in rows), "joke_or_meme_cue": sum(x["joke_or_meme_cue"] for x in rows),
        "not_english_like": sum(not x["english_like"] for x in rows),
        "exact_duplicates": sum(bool(x["dup_exact_of"]) for x in rows), "near_duplicates": sum(bool(x["dup_near_of"]) for x in rows),
        "self_thread_conversations": len({x["thread_group"] for x in rows if x["thread_group"]}),
        "quote_tweets_with_quoted_text": sum(x["quoted_text_available"] for x in rows),
        "tier": dict(collections.Counter(x["tier"] for x in rows)),
        "exclude_reasons": dict(collections.Counter(r for x in rows for r in x["exclude_reasons"]).most_common()),
        "tierA_per_year": dict(sorted(collections.Counter((x["created_at"] or "")[:4] for x in A).items())),
        "tierA_with_number": sum(x["has_number"] for x in A), "tierA_joke_cue": sum(x["joke_or_meme_cue"] for x in A),
    }
    (out / "audit_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
