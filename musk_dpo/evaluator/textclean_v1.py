"""Cleaning applied to every text the Musk style classifier sees, in training and at evaluation time."""
import html
import re

LINK = re.compile(r"https?://\S+")
LEAD_MENTIONS = re.compile(r"^(\s*@\w+)+\s*")


def clean(t):
    t = html.unescape(t or "")
    t = LINK.sub(" ", t)
    t = LEAD_MENTIONS.sub("", t)
    return " ".join(t.split())
