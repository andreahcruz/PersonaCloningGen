"""Checks for the unfinished-fragment trim. No model and no frozen outputs."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sentence_trim import trim_unfinished


def expect(name: str, condition: bool) -> None:
    if not condition:
        raise SystemExit(name)


def main() -> None:
    eos = trim_unfinished("The deal closed early and", "eos")
    expect("eos text stays", eos["text"] == "The deal closed early and" and not eos["trimmed"])

    finished = trim_unfinished("The deal closed. The team moved on.", "length")
    expect("finished length stays", not finished["trimmed"] and finished["text"].endswith("on."))

    cut = trim_unfinished(
        "The renewal held for the whole quarter and the customer stayed. The team then started to",
        "length",
    )
    expect("fragment removed", cut["trimmed"] and cut["text"].endswith("stayed."))
    expect("earlier sentence kept", cut["text"].startswith("The renewal held"))

    decimal = trim_unfinished("Price rose 3.5 percent and the renewal", "length")
    expect("decimal is not a boundary", decimal["reason"] == "no_sentence_boundary")

    name = trim_unfinished("Mr. Lemkin said the renewal would wait until", "length")
    expect("abbreviation is not a boundary", name["reason"] == "no_sentence_boundary")

    url = trim_unfinished("Read the note at https://example.com/a.b and then the team", "length")
    expect("url period is not a boundary", url["reason"] == "no_sentence_boundary")

    hashtag = trim_unfinished("The renewal held.\n#SaaStr #CEOlife", "length")
    expect("hashtag tail can follow a real sentence", hashtag["trimmed"] and hashtag["text"] == "The renewal held.")

    short = trim_unfinished("Yes. " + ("and " * 40), "length")
    expect("tiny kept prefix is refused", short["reason"] == "would_remove_most_of_the_response" and not short["trimmed"])
    print("trim checks passed")


if __name__ == "__main__":
    main()
