"""Extract Elon Musk's long-form posts (Tesla blog, Internet Archive copies) into one JSONL. Each post is kept only if
the author field right under its title names Elon Musk.

    python -I -X utf8 parse_longform.py --raw ../raw/longform --out ../data/longform/longform.jsonl
"""
import argparse
import hashlib
import html
import json
import pathlib
import re

TAG = re.compile(r"<[^>]+>")
CUT = re.compile(r"(?i)^(forward-looking statements|for more information on tesla|below is our email correspondence)")


def text_of(fragment):
    fragment = re.sub(r"(?is)<(script|style|figure|figcaption)[^>]*>.*?</\1>", " ", fragment)
    fragment = re.sub(r"(?i)</(p|h\d|li|div)>|<br\s*/?>", "\n", fragment)
    t = html.unescape(TAG.sub(" ", fragment))
    paras = [" ".join(p.split()) for p in t.split("\n")]
    return "\n\n".join(p for p in paras if p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for f in sorted(pathlib.Path(a.raw).glob("tesla_*.html")):
        raw = f.read_text(encoding="utf-8", errors="ignore")
        title = html.unescape(re.search(r"<title>(.*?)</title>", raw, re.S).group(1)).replace("| Tesla", "").strip()
        authors = re.findall(r'class="[^"]*author[^"]*"[^>]*>\s*([^<]{3,80})', raw)
        if not authors or "elon musk" not in html.unescape(authors[0]).lower():
            skipped.append({"file": f.name, "reason": f"first author is {authors[:1]}"})
            continue
        date = re.search(r'property="dc:date dc:created" content="([^"]+)"', raw)
        body = re.search(r'<div class="field field-name-body[^"]*"[^>]*>(.*?)</div>\s*</div>\s*</div>', raw, re.S)
        if not body:
            body = re.search(r'property="content:encoded"[^>]*>(.*?)</div>', raw, re.S)
        if not body:
            skipped.append({"file": f.name, "reason": "body not found"})
            continue
        text = text_of(body.group(1))
        # Cut what Elon did not write: SEC boilerplate, "for more information" footers, reprinted emails from others.
        paras = text.split("\n\n")
        cut = next((i for i, p in enumerate(paras) if CUT.match(p)), len(paras))
        text = "\n\n".join(paras[:cut])
        rows.append({"doc_id": "tesla_blog:" + f.stem.replace("tesla_", ""), "medium": "longform", "source": "tesla_blog",
                     "title": title, "date": date.group(1)[:10] if date else None, "author_field": html.unescape(authors[0]).strip(),
                     "text": text, "words": len(text.split()), "raw_sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    with open(out, "w", encoding="utf-8", newline="\n") as h:
        for r in rows:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in rows:
        print(f"{r['date']}  {r['words']:5d} words  {r['title']}")
    print("skipped:", skipped)
    print("total words:", sum(r["words"] for r in rows))


if __name__ == "__main__":
    main()
