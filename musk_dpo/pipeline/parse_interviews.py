"""Parse downloaded interview transcripts into Elon-only turns and question -> answer pairs.

Sources (raw HTML under ../raw/interviews/, never committed):
  lex/  Lex Fridman Podcast official transcripts (speaker in <span class="ts-name">)
  ted/  TED talks with Chris Anderson (paragraphs start "EM:" / "CA:", or full names)
  rev/  Rev.com transcripts ("Speaker (hh:mm:ss): text")

Only turns labelled as Elon Musk are kept as his text. The turn before an Elon turn is kept only as the question.
A document where no turn is labelled Elon Musk is skipped and reported (no guessing which "Speaker 1" he is).

    python -I -X utf8 parse_interviews.py --raw ../raw/interviews --out ../data/interviews
"""
import argparse
import hashlib
import html
import json
import pathlib
import re

ELON_NAMES = {"elon musk", "em", "elon", "musk"}
NOISE = re.compile(r"\((?:laughter|applause|laughs|music|cheering|video|audio)[^)]*\)|\[(?:inaudible|crosstalk|laughter|"
                   r"applause|music|silence|foreign language)[^\]]*\]|\(\s*\d{1,2}:\d{2}(?::\d{2})?\s*\)|‍", re.I)
TAG = re.compile(r"<[^>]+>")


def norm(t):
    t = html.unescape(t or "")
    t = NOISE.sub(" ", t)
    return " ".join(t.split()).strip()


def title_of(raw):
    m = re.search(r"<title>(.*?)</title>", raw, re.S)
    return norm(m.group(1)) if m else ""


def parse_lex(raw):
    turns, last = [], ""
    for m in re.finditer(r'<span class="ts-name">(.*?)</span>.*?<span class="ts-text">(.*?)</span>', raw, re.S):
        sp = norm(TAG.sub("", m.group(1))) or last      # an empty name continues the previous speaker
        last = sp
        turns.append((sp, norm(TAG.sub(" ", m.group(2)))))
    return turns


def parse_ted(raw):
    d = json.loads(re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', raw, re.S).group(1))
    paras = d["props"]["pageProps"]["transcriptData"]["translation"]["paragraphs"]
    turns, speaker = [], "Chris Anderson"            # TED interviews open with the host
    for p in paras:
        text = norm(" ".join(c["text"] for c in p["cues"]))
        m = re.match(r"^(EM|CA|Elon Musk|Chris Anderson)\s*:\s*(.*)$", text)
        if m:
            speaker = {"EM": "Elon Musk", "CA": "Chris Anderson"}.get(m.group(1), m.group(1))
            text = m.group(2)
        # a paragraph can hold a speaker change in the middle ("... CA: next question")
        for i, part in enumerate(re.split(r"\s(?=(?:EM|CA):\s)", text)):
            mm = re.match(r"^(EM|CA):\s*(.*)$", part)
            if mm:
                speaker = {"EM": "Elon Musk", "CA": "Chris Anderson"}[mm.group(1)]
                part = mm.group(2)
            if part.strip():
                turns.append((speaker, part.strip()))
    return turns


def parse_rev(raw):
    body = TAG.sub(" ", raw)
    body = html.unescape(body)
    # A name is 1-4 capitalized words (no full stops), so "Right. Elon Musk (" gives "Elon Musk", not "Right. Elon Musk".
    pat = re.compile(r"(?<![A-Za-z])((?:[A-Z][A-Za-z'\-]*|\d+)(?: (?:[A-Z][A-Za-z'\-]*|\d+)){0,3}) \(\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*\):")
    marks = list(pat.finditer(body))
    turns = []
    for a, b in zip(marks, marks[1:] + [None]):
        text = body[a.end(): b.start() if b else len(body)]
        if b is None:                                 # cut the page footer after the last turn
            text = re.split(r"\s(?:Topics:|Hungry For More\?|Transcribe Your Own Content|Try Rev|Subscribe|Related Transcripts)", text)[0]
        turns.append([norm(a.group(1)), norm(text)])
    # A capitalized word at the end of the previous sentence can still stick to the name ("America Elon Musk").
    # Names seen at least 3 times are trusted; a longer label ending in a trusted name is split back.
    counts = {}
    for sp, _ in turns:
        counts[sp] = counts.get(sp, 0) + 1
    trusted = sorted((n for n, c in counts.items() if c >= 3), key=len, reverse=True)
    for i, (sp, tx) in enumerate(turns):
        if counts[sp] < 3:
            for n in trusted:
                if sp.endswith(" " + n):
                    if i > 0:
                        turns[i - 1][1] = (turns[i - 1][1] + " " + sp[: -len(n)].strip()).strip()
                    turns[i][0] = n
                    break
    return [tuple(t) for t in turns]


def merge(turns):
    """Join consecutive turns by the same speaker; drop empty ones."""
    out = []
    for sp, tx in turns:
        if not tx:
            continue
        if out and out[-1][0] == sp:
            out[-1] = (sp, out[-1][1] + " " + tx)
        else:
            out.append((sp, tx))
    return out


def is_elon(sp):
    return sp.lower().strip() in ELON_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw_dir, out = pathlib.Path(a.raw), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parsers = {"lex": parse_lex, "ted": parse_ted, "rev": parse_rev}
    docs, turns_out, pairs, skipped = [], [], [], []
    for src, fn in parsers.items():
        for f in sorted((raw_dir / src).glob("*.html")):
            raw = f.read_text(encoding="utf-8", errors="ignore")
            title = title_of(raw)
            if "page not found" in title.lower() or "search" in f.stem:
                continue
            try:
                turns = merge(fn(raw))
            except Exception as e:                    # noqa: BLE001  report, never guess
                skipped.append({"file": f"{src}/{f.name}", "reason": f"parse error: {e!r}"})
                continue
            speakers = {}
            for sp, tx in turns:
                speakers[sp] = speakers.get(sp, 0) + len(tx.split())
            elon_words = sum(w for sp, w in speakers.items() if is_elon(sp))
            if not elon_words:
                skipped.append({"file": f"{src}/{f.name}", "reason": "no turn labelled Elon Musk", "speakers": speakers})
                continue
            doc_id = f"{src}:{f.stem}"
            docs.append({"doc_id": doc_id, "source": src, "title": title, "file": f"{src}/{f.name}",
                         "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "turns": len(turns),
                         "elon_words": elon_words, "speakers_words": speakers})
            for i, (sp, tx) in enumerate(turns):
                turns_out.append({"doc_id": doc_id, "idx": i, "speaker": sp, "is_elon": is_elon(sp), "text": tx})
                if is_elon(sp) and i > 0 and not is_elon(turns[i - 1][0]):
                    pairs.append({"doc_id": doc_id, "idx": i, "question_speaker": turns[i - 1][0],
                                  "question": turns[i - 1][1], "answer": tx, "answer_words": len(tx.split())})
    with open(out / "turns.jsonl", "w", encoding="utf-8", newline="\n") as h:
        for r in turns_out:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "qa_pairs.jsonl", "w", encoding="utf-8", newline="\n") as h:
        for r in pairs:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {"documents": docs, "skipped": skipped, "n_docs": len(docs), "n_turns": len(turns_out),
              "n_elon_turns": sum(r["is_elon"] for r in turns_out), "n_pairs": len(pairs),
              "elon_words_total": sum(d["elon_words"] for d in docs)}
    (out / "interviews_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for d in docs:
        print(f"{d['doc_id'][:70]:70s} turns {d['turns']:4d}  elon words {d['elon_words']:6d}  speakers {list(d['speakers_words'])[:5]}")
    for s in skipped:
        print("SKIPPED", s)
    print({k: v for k, v in report.items() if k.startswith("n_") or k == "elon_words_total"})


if __name__ == "__main__":
    main()
