"""Cleaning applied to every text the Musk style classifier sees, in training and at evaluation time.

v2 (2026-12-01): typography is normalized. Elon's iPhone tweets use curly apostrophes and quotes; the negatives
(Lemkin's X posts, plain Llama text) mostly use straight ones. The v1 classifier learned "curly = Musk", and the
full-data DPO models exploited it (94-97% of their posts opened with a curly quote). Curly and straight forms are
now the same character, and a lone quote mark wrapping the whole post is removed, before any scoring or training.
The v1 cleaner is kept as textclean_v1.py, with its model in model_v1/.
"""
import html
import re

LINK = re.compile(r"https?://\S+")
LEAD_MENTIONS = re.compile(r"^(\s*@\w+)+\s*")
TYPO = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "′": "'", " ": " "})
VERSION = "v2-typography"


def clean(t):
    t = html.unescape(t or "")
    t = t.translate(TYPO).replace("…", "...")
    t = LINK.sub(" ", t)
    t = LEAD_MENTIONS.sub("", t)
    t = " ".join(t.split())
    if t.startswith('"') and t.count('"') % 2 == 1:      # a lone opening quote around the post
        t = t[1:].lstrip()
    if t.endswith('"') and t.count('"') % 2 == 1:        # a lone closing quote
        t = t[:-1].rstrip()
    if len(t) > 1 and t[0] == '"' and t[-1] == '"' and t.count('"') == 2:
        t = t[1:-1].strip()
    return t
