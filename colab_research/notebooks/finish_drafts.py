"""Output clean-up #2 (after trim_footers.py): finish a cut-off draft and keep it inside Kevin's length band.
  1. drop a trailing unfinished sentence (the draft was cut by the token cap)
  2. if the draft is over MAX_WORDS, cut at the last paragraph end that fits, then repeat step 1
This is post-processing of the model's text, not a model change. Raw text is kept in text_before_finish.
    python -X utf8 finish_drafts.py --in ../results/checkpoint250_trimmed/drafts.jsonl --out ../results/checkpoint250_trimmed_finished/drafts.jsonl
"""
import argparse, json, pathlib, re

MAX_WORDS = 1100        # Kevin's band is 40-1200 words; a margin keeps the cut inside it
END = re.compile(r'[.!?]["”’)]*$')


def finish(text):
    s = text.rstrip()
    if len(s.split()) > MAX_WORDS:
        kept, n = [], 0
        for para in s.split("\n"):
            w = len(para.split())
            if kept and n + w > MAX_WORDS:
                break
            kept.append(para); n += w
        s = "\n".join(kept).rstrip()
    if s and not END.search(s):
        cut = max((m.end() for m in re.finditer(r'[.!?]["”’)]*(?=\s|$)', s)), default=0)
        if cut > 0.5 * len(s):                       # only trim a short unfinished tail, never half the draft
            s = s[:cut].rstrip()
    return s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="src", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    out, changed = [], 0
    for r in rows:
        new = finish(r["text"]); r2 = dict(r)
        r2["text_before_finish"] = r["text"]; r2["text"] = new; r2["words"] = len(new.split())
        r2["arm"] = r["arm"] + "_finished"; changed += new != r["text"].rstrip(); out.append(r2)
    p = pathlib.Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    print(f"changed {changed} of {len(rows)} drafts -> {p}")


if __name__ == "__main__":
    main()
