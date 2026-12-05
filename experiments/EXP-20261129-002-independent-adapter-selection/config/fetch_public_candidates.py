"""Fetch public post-scrape SaaStr URLs into the quarantine directory. Does not train or score."""
from __future__ import annotations

import hashlib
import html
import json
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

META = Path(r"D:\hf-models\quarantine\lemkin-independent\candidate_metadata.json")
OUT = Path(r"D:\hf-models\quarantine\lemkin-independent\extracts")
LEDGER = Path(r"D:\hf-models\quarantine\lemkin-independent\fetch_ledger.jsonl")


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.capture = 0
        self.skip = 0
        self.mute = False
        self.parts: list[str] = []
        self.authors: list[tuple[str, str]] = []
        self.author_open = False
        self.href = ""
        self.og_title = ""
        self.canonical = ""
        self._meta = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = {key: value or "" for key, value in attrs}
        classes = set(attr.get("class", "").split())
        if tag == "meta" and attr.get("property") == "og:title":
            self.og_title = html.unescape(attr.get("content", ""))
        if tag == "link" and attr.get("rel") == "canonical":
            self.canonical = attr.get("href", "")
        if tag == "a" and "author" in attr.get("rel", "").split():
            self.author_open = True
            self.href = attr.get("href", "")
        if self.capture and (tag in {"script", "style", "noscript"} or "saboxplugin" in classes or "sharedaddy" in classes):
            self.skip += 1
            if "saboxplugin" in classes:
                self.mute = True
        if tag == "div" and "entry-content" in classes and self.capture == 0:
            self.capture = 1
        elif self.capture and tag == "div":
            self.capture += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self.author_open:
            self.author_open = False
        if self.capture and tag in {"script", "style", "noscript"} and self.skip:
            self.skip -= 1
        if self.capture and tag == "div":
            self.capture -= 1
            if self.capture == 0:
                self.mute = False

    def handle_data(self, data: str) -> None:
        if self.author_open:
            text = " ".join(data.split())
            if text:
                self.authors.append((self.href, text))
        if self.capture > 0 and self.skip == 0 and not self.mute:
            self.parts.append(data)


def lemkin_byline(authors: list[tuple[str, str]]) -> bool:
    for href, name in authors:
        if name == "Jason Lemkin" and "jasonlkn" in href:
            return True
    return False


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    items = json.loads(META.read_text(encoding="utf-8"))["items"]
    done = set()
    if LEDGER.exists():
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["url"])
    with LEDGER.open("a", encoding="utf-8") as handle:
        for index, item in enumerate(items, start=1):
            url = item["url"]
            if url in done:
                continue
            record = {"url": url, "lastmod": item.get("lastmod"), "status": None}
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "DATA298B-research/1.0"})
                with urllib.request.urlopen(request, timeout=40) as response:
                    record["status"] = response.status
                    record["final_url"] = response.geturl()
                    page_html = response.read().decode("utf-8", "replace")
                parser = Page()
                parser.feed(page_html)
                text = " ".join(" ".join(parser.parts).split())
                record.update({
                    "title": parser.og_title,
                    "canonical": parser.canonical,
                    "authors": [{"href": href, "name": name} for href, name in parser.authors],
                    "lemkin_byline": lemkin_byline(parser.authors),
                    "words": len(text.split()),
                    "text": text,
                })
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                record["error"] = type(exc).__name__
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 25 == 0 or record.get("lemkin_byline"):
                print(index, record.get("status"), record.get("lemkin_byline"), record.get("words"), flush=True)
            time.sleep(0.35)
    print("fetch_complete", flush=True)


if __name__ == "__main__":
    main()
