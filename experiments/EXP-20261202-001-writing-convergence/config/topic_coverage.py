"""Count eligible social posts and keyword-family hits. Prints counts only."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
JOINT = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"

FAMILIES = {
    "founder_led_sales": ("founder-led", "founders should sell", "founder led sales", "founders selling"),
    "sales_leadership": ("vp of sales", "first vp", "sales manager", "cro ", "head of sales"),
    "fundraising": ("series a", "series b", "seed round", "venture", "raised", "fundrais"),
    "retention": ("retention", "renewal", "net revenue", "nrr", "logo retention"),
    "churn": ("churn", "logo churn"),
    "hiring": ("hire", "hiring", "recruiter", "first ae", "head of"),
    "pmf": ("product-market", "product market fit", "pmf"),
    "ai": (" ai ", "artificial intelligence", "gpt", "llm"),
    "efficiency": ("burn", "efficiency", "rule of 40", "cac", "magic number"),
    "customer_success": ("customer success", "csm", "onboarding"),
    "pricing": ("pricing", "price increase", "raise prices"),
    "outbound": ("outbound", "sdr", "cold email"),
    "multi_product": ("second product", "multi-product", "packaging"),
}


def main() -> None:
    counts = Counter()
    words = Counter()
    hits = Counter()
    any_hit = Counter()
    for line in JOINT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") != "persona" or row.get("medium") not in {"x", "linkedin"}:
            continue
        medium = row["medium"]
        counts[medium] += 1
        text = " " + " ".join((row.get("output") or "").casefold().split()) + " "
        n = len(text.split())
        words[medium] += n
        matched = False
        for name, phrases in FAMILIES.items():
            if any(phrase in text for phrase in phrases):
                hits[f"{medium}:{name}"] += 1
                matched = True
        if matched:
            any_hit[medium] += 1
    print("posts", dict(counts), "mean_words", {k: round(words[k] / counts[k], 1) for k in counts})
    print("any family", dict(any_hit))
    for key, value in sorted(hits.items()):
        print(key, value)


if __name__ == "__main__":
    main()
