"""Known cases for the corrected checker. These are the defects from EXP-20261117-002."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_v2 import assess, names, quantities


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def main() -> None:
    same = assess("We hit $200k.", "We hit $200,000.")
    require("usd_changed" not in same["hard"], "200k and 200,000 must match")
    changed = assess("The budget was $250.", "The budget was $250,000.")
    require("usd_changed" in changed["hard"], "250 and 250,000 must differ")
    words = assess("Interview at least 30 reps.", "Interview at least thirty reps.")
    require("small_number_changed" not in words["warnings"], "30 and thirty must match")
    added = assess("He had a $4m budget and $400,000.", "He had a $4 offering.")
    require("usd_changed" in added["hard"], "a new 4-dollar figure must fail")
    dropped = assess("Pluralsight had $400m ARR, growing 20%.", "Pluralsight was acquired.")
    require("usd_changed" in dropped["hard"] and "percent_changed" in dropped["hard"], "dropped ARR and growth must fail")
    opening = names("The company hired Colin Yasukochi.")
    require("Colin Yasukochi" in opening["names"], "person name must be kept")
    require(all(not item.startswith("The ") for item in opening["names"]), "sentence-initial The is not a name")
    kept = assess("Colin Yasukochi led Wiz.", "Colin Yasukochi led the team.")
    require("name_missing" not in kept["hard"], "a preserved name must not fail")
    lost = assess("Colin Yasukochi led Wiz.", "The CRO led the team.")
    require("name_missing" in lost["hard"], "a deleted person must fail")
    title = names("However, the deal closed. Additionally, sales grew.")
    require(title["names"] == [], "connectives are not names")
    heading = names("Territory Matters More Than Tech Stack")
    require(heading["names"] == [], "a title-case heading is not a person name")
    print("verify_v2 checks passed")
    print(quantities("between $1m and $20m, or $5m and $10m ARR"))


if __name__ == "__main__":
    main()
