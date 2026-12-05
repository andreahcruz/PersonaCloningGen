"""Write the development panel. Topics are application requests, not reserved titles."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]

MEDIA = ("blog", "x", "linkedin")
INSTRUCTION = {
    "blog": "Write a blog post in the style of Jason Lemkin about: {subject}",
    "x": "Write an X post in the style of Jason Lemkin about: {subject}",
    "linkedin": "Write a LinkedIn post in the style of Jason Lemkin about: {subject}",
}


def pack(stage: str, slug: str, subject: str, frequency: str, breadth: str, groups: list[list[str]], seed: int) -> list[dict]:
    rows = []
    for offset, medium in enumerate(MEDIA):
        rows.append({
            "key": f"{stage[:1]}-{slug}-{medium}",
            "stage": stage,
            "medium": medium,
            "seed": seed + offset,
            "subject": subject,
            "topic_family": slug,
            "frequency": frequency,
            "breadth": breadth,
            "topic_groups": groups,
            "instruction": INSTRUCTION[medium].format(subject=subject),
        })
    return rows


def main() -> None:
    requests = []
    screen = [
        ("founder", "how long a founder should keep selling before hiring a VP of Sales", "thin", "specific", [["founder"], ["sell", "sales", "selling"]], 2987101),
        ("retention", "keeping customers after the first renewal", "moderate", "specific", [["customer", "customers"], ["renew", "retention", "stay"]], 2987104),
        ("fundraising", "what a founder should know before raising a Series B", "moderate", "specific", [["rais", "series", "investor", "round"]], 2987107),
        ("ai", "where AI actually helps a sales team", "frequent", "specific", [["ai", "artificial"]], 2987110),
    ]
    for item in screen:
        requests.extend(pack("screen", *item))
    confirmation = [
        ("leadership", "what a VP of Sales has to own in the first two quarters", "frequent", "specific", [["vp", "leader"], ["sales"]], 2987201),
        ("churn", "what logo churn in the first year tells the founder", "thin", "specific", [["churn"]], 2987204),
        ("success", "when customer success should be separate from sales", "moderate", "specific", [["customer success", "onboarding", "renewal"]], 2987207),
        ("pricing", "how to raise prices without losing the customers who already bought", "thin", "specific", [["price", "pricing"]], 2987210),
        ("pmf", "how a founder can tell the product has found a market", "thin", "specific", [["product-market", "product market", "market fit", "found a market"]], 2987213),
        ("efficiency", "when growth is too expensive for the cash the company has", "thin", "broad", [["burn", "efficient", "efficiency", "cash"]], 2987216),
        ("metrics", "which SaaS metrics a board should look at every month", "outside", "broad", [["metric", "nrr", "arr", "retention", "churn"]], 2987219),
        ("scaling", "what breaks when a startup passes about fifty people", "outside", "broad", [["fifty", "50", "people", "team", "scale"]], 2987222),
        ("enterprise", "what changes when the buyer is a large company instead of a founder", "outside", "specific", [["enterprise", "large company", "large"]], 2987225),
        ("hiring", "when to hire the first account executive", "frequent", "specific", [["account executive", "first sales", "hire"]], 2987228),
    ]
    for item in confirmation:
        requests.extend(pack("confirmation", *item))
    extra_families = ("leadership", "pmf", "enterprise")
    for row in requests:
        if row["stage"] == "confirmation" and row["topic_family"] in extra_families:
            copy = dict(row)
            copy["stage"] = "extra_seed"
            copy["key"] = "e-" + row["key"]
            copy["seed"] = row["seed"] + 17
            requests.append(copy)
    requests.extend([
        {
            "key": "t-dear-renewal",
            "stage": "tasks",
            "medium": "dear_saastr",
            "seed": 2987301,
            "subject": "a champion leaving before renewal",
            "topic_family": "dear-renewal",
            "frequency": "task",
            "breadth": "specific",
            "topic_groups": [["renew"]],
            "instruction": "Dear SaaStr: my champion left and the renewal is in sixty days. What should I do?",
        },
        {
            "key": "t-dear-pmf",
            "stage": "tasks",
            "medium": "dear_saastr",
            "seed": 2987302,
            "subject": "usage without payment",
            "topic_family": "dear-pmf",
            "frequency": "task",
            "breadth": "specific",
            "topic_groups": [["pay", "product", "market"]],
            "instruction": "Dear SaaStr: we have usage but nobody will pay. Is that product-market fit?",
        },
        {
            "key": "t-open-vp",
            "stage": "tasks",
            "medium": "opening",
            "seed": 2987303,
            "subject": "hiring the first VP of Sales",
            "topic_family": "opening-vp",
            "frequency": "task",
            "breadth": "specific",
            "topic_groups": [["vp", "sales"]],
            "instruction": "Write the opening of a blog post in the style of Jason Lemkin about: hiring the first VP of Sales. Write only the opening.",
        },
        {
            "key": "t-open-price",
            "stage": "tasks",
            "medium": "opening",
            "seed": 2987304,
            "subject": "raising prices on existing customers",
            "topic_family": "opening-price",
            "frequency": "task",
            "breadth": "specific",
            "topic_groups": [["price"]],
            "instruction": "Write the opening of a blog post in the style of Jason Lemkin about: raising prices on existing customers. Write only the opening.",
        },
        {
            "key": "t-cont-vp",
            "stage": "tasks",
            "medium": "continuation",
            "seed": 2987305,
            "subject": "the first VP of Sales",
            "topic_family": "continuation-vp",
            "frequency": "task",
            "breadth": "specific",
            "topic_groups": [["pipeline", "vp", "sell"]],
            "instruction": "Write the continuation of this Jason Lemkin blog opening. Do not repeat the opening.\n\nOpening: The first VP of Sales is not a magic hire. Most founders bring one in because they are tired of selling, and then they are surprised when the pipeline was never real.",
        },
        {
            "key": "t-cont-price",
            "stage": "tasks",
            "medium": "continuation",
            "seed": 2987306,
            "subject": "a price increase",
            "topic_family": "continuation-price",
            "frequency": "task",
            "breadth": "specific",
            "topic_groups": [["price", "customer"]],
            "instruction": "Write the continuation of this Jason Lemkin blog opening. Do not repeat the opening.\n\nOpening: A price increase feels like a product decision. It is usually a customer-selection decision, and the customers who leave are telling you who the product was actually for.",
        },
    ])
    keys = [row["key"] for row in requests]
    if len(keys) != len(set(keys)):
        raise SystemExit("duplicate panel key")
    subjects = [(row["stage"], row["subject"], row["medium"]) for row in requests]
    if len(subjects) != len(set(subjects)):
        raise SystemExit("duplicate subject")
    panel = {
        "role": "development only; not an independent final test",
        "reserved_sets_not_used": [
            "376 reserved blog families",
            "consumed 64-title panel",
            "independent social-media reserves",
        ],
        "common_instruction": "Direct Llama-3 chat template, one user turn, no supplemental context.",
        "requests": requests,
    }
    destination = EXP / "DEVELOPMENT_EVALUATION_PANEL.json"
    destination.write_text(json.dumps(panel, indent=2), encoding="utf-8")
    print(json.dumps({"requests": len(requests), "by_stage": {stage: sum(row["stage"] == stage for row in requests) for stage in ("screen", "confirmation", "extra_seed", "tasks")}}))


if __name__ == "__main__":
    main()
