"""Frozen split of the interview transcripts BY DOCUMENT (a whole interview is in one split only), and the
question -> answer pairs usable for training.

val and test are fixed by hand so they cover different hosts and years (about 8% of Elon's words each):
  val : TED 2013 (Chris Anderson), WEF Davos (Laurence Fink), Fox (Larry Kudlow)
  test: TED2022 live (Chris Anderson), Fox / Bret Baier (DOGE)

    python -I -X utf8 split_interviews.py --dir ../data/interviews
"""
import argparse
import json
import pathlib

VAL = {"ted:elon_musk_the_mind_behind_tesla_spacex_solarcity", "rev:musk-speaks-at-wef", "rev:elon-musk-fox-interview"}
TEST = {"ted:elon_musk_ted2022_live", "rev:musk-and-doge-on-brett-baier"}
MIN_ANSWER_WORDS, MIN_QUESTION_WORDS = 8, 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    rep = json.loads((d / "interviews_report.json").read_text(encoding="utf-8"))
    split = {x["doc_id"]: ("val" if x["doc_id"] in VAL else "test" if x["doc_id"] in TEST else "train") for x in rep["documents"]}
    assert VAL | TEST <= set(split), "a fixed val/test document is missing"
    pairs = [json.loads(l) for l in open(d / "qa_pairs.jsonl", encoding="utf-8")]
    stats = {}
    with open(d / "qa_pairs_split.jsonl", "w", encoding="utf-8", newline="\n") as h:
        for p in pairs:
            p["split"] = split[p["doc_id"]]
            p["usable"] = p["answer_words"] >= MIN_ANSWER_WORDS and len(p["question"].split()) >= MIN_QUESTION_WORDS
            h.write(json.dumps(p, ensure_ascii=False) + "\n")
            s = stats.setdefault(p["split"], {"docs": set(), "pairs": 0, "usable_pairs": 0, "elon_words_usable": 0})
            s["docs"].add(p["doc_id"])
            s["pairs"] += 1
            s["usable_pairs"] += p["usable"]
            s["elon_words_usable"] += p["answer_words"] if p["usable"] else 0
    for s in stats.values():
        s["docs"] = sorted(s["docs"])
    (d / "split_manifest.json").write_text(json.dumps({"by_document": split, "rule": {"min_answer_words": MIN_ANSWER_WORDS,
                                                       "min_question_words": MIN_QUESTION_WORDS}, "stats": stats}, indent=1) + "\n", encoding="utf-8")
    for k in ("train", "val", "test"):
        s = stats[k]
        print(f"{k:5s} docs {len(s['docs']):2d} | pairs {s['pairs']:4d} | usable {s['usable_pairs']:4d} | Elon words in usable answers {s['elon_words_usable']:6d}")


if __name__ == "__main__":
    main()
