"""Fetch one public SaaStr page and print authorship markup only."""
import re
import urllib.request

url = "https://www.saastr.com/as-the-year-winds-down-get-some-rest-or-youll-end-up-washing-out-in-year-5/"
req = urllib.request.Request(url, headers={"User-Agent": "DATA298B-research/1.0"})
html = urllib.request.urlopen(req, timeout=40).read().decode("utf-8", "replace")
print("len", len(html))
print("jason_count", html.lower().count("jason"))
print("lemkin_count", html.lower().count("lemkin"))
title = re.search(r"<title>(.*?)</title>", html, re.I | re.S)
print("title", re.sub(r"\s+", " ", title.group(1))[:160] if title else None)
for match in re.finditer(r"<meta[^>]+>", html, re.I):
    tag = match.group(0)
    if "author" in tag.lower() or "og:title" in tag.lower():
        print("meta", re.sub(r"\s+", " ", tag)[:240])
for match in re.finditer(r"<[^>]{0,180}entry-content[^>]{0,80}>", html):
    print("tag", re.sub(r"\s+", " ", match.group(0))[:220])
shown = 0
for match in re.finditer(r".{0,90}lemkin.{0,90}", html, re.I):
    print("hit", re.sub(r"\s+", " ", match.group(0))[:220])
    shown += 1
    if shown >= 12:
        break
