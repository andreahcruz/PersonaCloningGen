import json
from pathlib import Path

base = Path("experiments/EXP-20261115-002-style-eligibility-audit/raw")
for name in ("short_x_candidates.json", "short_linkedin_candidates.json"):
    rows = json.loads((base / name).read_text(encoding="utf-8"))
    print("\n====", name, len(rows))
    for row in rows:
        text = row["text"].replace("\n", " / ")
        print(
            f"{row['bucket']}\t{row['source_id']}\t{row['words']}w/{row['body_tokens']}tok\t"
            f"{row['authorship']}\t{row['authorship_rule']}\turl={row['has_url']}\tpromo={row['promo_event_regex']}"
        )
        print("   ", text[:500])
