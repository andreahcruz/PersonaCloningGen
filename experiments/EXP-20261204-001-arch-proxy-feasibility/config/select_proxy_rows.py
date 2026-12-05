"""Choose three validation prompts per medium and a 144-row training pool.

Does not read the test split. Does not modify source files.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
SEED = 29804
NUMBER = re.compile(r"\d|%|\$")
OPINION = re.compile(r"\b(why|should|don't|dont|hire|founder|team|culture|friend|partner|competitor)\b", re.I)
FAMILIAR = re.compile(r"\b(arr|saas|sales|revenue|customer|pipeline|quota|churn)\b", re.I)


def load() -> list[dict]:
    rows = []
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") == "test":
                continue
            title = (row.get("title") or row.get("instruction") or "").strip()
            body = (row.get("body") or "").strip()
            if not title or not body:
                continue
            rows.append({
                "id": row.get("id"),
                "group_id": row.get("group_id"),
                "split": row.get("split"),
                "medium": row.get("source"),
                "title": title,
                "instruction": (row.get("instruction") or "").strip(),
                "body": body,
                "tokens": int(row.get("tokens") or 0),
            })
    return rows


FIXED_PROMPTS = [
    {
        "request_id": "blog-familiar",
        "kind": "familiar",
        "medium": "blog",
        "id": "blog:2138",
        "request": "Write a blog post about: sales and marketing executives knowing the product cold before they start.",
    },
    {
        "request_id": "blog-fact",
        "kind": "fact",
        "medium": "blog",
        "id": "blog:3283",
        "request": "Write a blog post about: bootstrapping a SaaS company and how many extra years that can add before an IPO.",
    },
    {
        "request_id": "blog-opinion",
        "kind": "opinion",
        "medium": "blog",
        "id": "blog:2802",
        "request": "Write a blog post about: why a SaaS company may want a CRO or COO earlier than it used to.",
    },
    {
        "request_id": "linkedin-familiar",
        "kind": "familiar",
        "medium": "linkedin",
        "id": "linkedin:14",
        "request": "Write a LinkedIn post about: a founder whose real constraint is time, while running a fund and shipping production software.",
    },
    {
        "request_id": "linkedin-fact",
        "kind": "fact",
        "medium": "linkedin",
        "id": "linkedin:53",
        "request": "Write a LinkedIn post about: four vendors in 30 days offering to waive a migration fee for an AI product, and whether that offer is a gift.",
    },
    {
        "request_id": "linkedin-opinion",
        "kind": "opinion",
        "medium": "linkedin",
        "id": "linkedin:150",
        "request": "Write a LinkedIn post about: founder retention payments compared with a VC liquidation preference.",
    },
    {
        "request_id": "x-familiar",
        "kind": "familiar",
        "medium": "x",
        "id": "x:15",
        "request": "Write an X post about: the best people getting better, and not loading so much on them that they break.",
    },
    {
        "request_id": "x-fact",
        "kind": "fact",
        "medium": "x",
        "id": "x:33",
        "request": "Write an X post about: an AI agent that told a customer the price was four times higher because the agent had not been trained on its own product.",
    },
    {
        "request_id": "x-opinion",
        "kind": "opinion",
        "medium": "x",
        "id": "x:16",
        "request": "Write an X post about: who buys B2B software, and how that buyer is shifting because of AI.",
    },
]


def pick_prompts(rows: list[dict]) -> list[dict]:
    by_id = {row["id"]: row for row in rows}
    chosen = []
    for spec in FIXED_PROMPTS:
        source = by_id[spec["id"]]
        if source["split"] != "validation" or source["medium"] != spec["medium"]:
            raise SystemExit(f"{spec['id']} is not a {spec['medium']} validation row")
        chosen.append({
            **spec,
            "group_id": source["group_id"],
            "source_tokens": source["tokens"],
        })
    return chosen


def training_pool(rows: list[dict], prompts: list[dict]) -> list[dict]:
    blocked = {row["group_id"] for row in prompts}
    random.seed(SEED)
    selected = []
    for medium in ("blog", "linkedin", "x"):
        pool = [
            row for row in rows
            if row["split"] == "train" and row["medium"] == medium and row["group_id"] not in blocked
            and 40 <= row["tokens"] <= {"x": 160, "linkedin": 700, "blog": 1800}[medium]
        ]
        random.shuffle(pool)
        take = pool[:48]
        if len(take) < 48:
            raise SystemExit(f"{medium} training pool has {len(take)}")
        selected.extend(take)
    recipes = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    for index, row in enumerate(selected):
        row["recipe"] = recipes[index % len(recipes)]
        row["body"] = row["body"]
    return selected


def main() -> None:
    rows = load()
    prompts = pick_prompts(rows)
    train = training_pool(rows, prompts)
    # Keep bodies for training rows. Prompts do not store the validation target body.
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw/proxy_prompts.json").write_text(json.dumps(prompts, indent=2), encoding="utf-8")
    (EXP / "raw/proxy_train_pool.json").write_text(json.dumps(train), encoding="utf-8")
    print(json.dumps({
        "prompts": [{key: row[key] for key in ("request_id", "medium", "kind", "id", "request")} for row in prompts],
        "train": len(train),
        "recipes": {recipe: sum(row["recipe"] == recipe for row in train) for recipe in ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]},
    }, indent=2))


if __name__ == "__main__":
    main()
