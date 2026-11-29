"""Remove website-footer leftovers from finished drafts, and write a new arm file for score_drafts.py.

Kevin's `strip_footer_noise` (spark_jobs/corpus_footer_scrub.py) handles "Related Posts" blocks and the tweet tail. It does
not catch the tails checkpoint-250 actually writes, which also occur in 3-9% of the training blogs:
    More here: <title>            A related post here: <title>        More on that here: <title>
    (Note: an updated SaaStr Classic answer ...)                      bare URL / pic.twitter.com lines at the end
This script applies Kevin's function first, then cuts at these markers, but only in the last part of the draft so a
mid-article mention is never removed. The raw text is kept in `text_raw`. This is output clean-up, not a model change.

    python -X utf8 trim_footers.py --in ../results/checkpoint250/drafts.jsonl --out ../results/checkpoint250_trimmed/drafts.jsonl
"""
import argparse
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
for _spark in (HERE.parent.parent / "spark_jobs", HERE.parent.parent / "298P" / "spark_jobs"):  # in the repo, or next to it
    if (_spark / "corpus_footer_scrub.py").exists():
        sys.path.insert(0, str(_spark))
        break
from corpus_footer_scrub import strip_footer_noise  # Kevin's own function

ZONE = 0.5  # a marker only counts in the last half of the draft

MARKERS = [
    re.compile(r"(?im)^[ \t]*more here[ \t]*:?[ \t]*$"),
    re.compile(r"(?im)^[ \t]*more on (?:that|this) here[ \t]*:?[ \t]*$"),
    re.compile(r"(?im)^[ \t]*(?:a )?related (?:post|article|deep dive|read)[^\n]{0,40}here[ \t]*:?[ \t]*$"),
    re.compile(r"(?im)[ \t]*more on (?:that|this) here[ \t]*:[ \t]*\n"),          # inline at the end of a sentence
    re.compile(r"(?im)^[ \t]*\(?note[ \t]*:[ \t]*an updated[^\n]*$"),  # also matches a cut-off stop-string fragment
]
TRAILING_URL = re.compile(r"(?im)(?:\n[ \t]*(?:https?://\S+|www\.\S+|pic\.twitter\.com/\S+)[ \t]*)+\s*\Z")


def trim(text: str) -> str:
    s = strip_footer_noise(text or "").rstrip()
    zone = int(len(s) * ZONE)
    cut = len(s)
    for rx in MARKERS:
        for m in rx.finditer(s):
            if m.start() >= zone:
                cut = min(cut, m.start())
    s = s[:cut].rstrip()
    s = TRAILING_URL.sub("", s).rstrip()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.src, encoding="utf-8") if line.strip()]
    out_rows, changed = [], 0
    for r in rows:
        new = trim(r["text"])
        r2 = dict(r)
        r2["text_raw"] = r["text"]
        r2["text"] = new
        r2["words"] = len(new.split())
        r2["footer_trimmed"] = new != r["text"].rstrip()
        r2["arm"] = r["arm"] + "_trimmed"
        changed += r2["footer_trimmed"]
        out_rows.append(r2)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    print(f"trimmed {changed} of {len(rows)} drafts -> {out}")


if __name__ == "__main__":
    main()
