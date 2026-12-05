"""Train one frozen logistic regression if the pair gate passes.

No generator weights are updated. Development families are scored once.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
GATES = json.loads((EXP / "config/gates.json").read_text(encoding="utf-8"))


def median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def balanced_accuracy(gold: list[int], predicted: list[int]) -> float:
    scores = []
    for label in (0, 1):
        index = [i for i, value in enumerate(gold) if value == label]
        if not index:
            return 0.0
        scores.append(sum(predicted[i] == label for i in index) / len(index))
    return sum(scores) / len(scores)


def bootstrap(gold: list[int], predicted: list[int]) -> dict:
    rng = random.Random(20261117)
    draws = []
    for _ in range(1000):
        chosen = [rng.randrange(len(gold)) for _ in gold]
        draws.append(balanced_accuracy([gold[i] for i in chosen], [predicted[i] for i in chosen]))
    draws.sort()
    return {"lower_95": draws[24], "upper_95": draws[974], "mean": sum(draws) / len(draws)}


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "CONTRASTIVE_PAIR_CANDIDATES.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    suitable = [row for row in rows if row["label"] == "SUITABLE_CANDIDATE"]
    families = {row["group_id"] for row in suitable}
    if len(families) != len(suitable):
        raise SystemExit("a suitable family appears more than once")
    both = {row["group_id"] for row in suitable if row["partition"] == "train"} & {row["group_id"] for row in suitable if row["partition"] == "dev"}
    if both:
        raise SystemExit("a family is on both sides of the split")
    train_rows = [row for row in suitable if row["partition"] == "train"]
    dev_rows = [row for row in suitable if row["partition"] == "dev"]
    per_medium = Counter(row["medium"] for row in train_rows)
    openings = Counter(" ".join(row["rewrite_text"].lower().split()[:6]) for row in suitable)
    opening_share = 0 if not suitable else openings.most_common(1)[0][1] / len(suitable)
    ratio = median([row["word_ratio"] for row in suitable]) if suitable else 0
    gate = GATES["train_gate"]
    decision = {
        "suitable": len(suitable),
        "suitable_dev": len(dev_rows),
        "train_per_medium": dict(per_medium),
        "median_word_ratio": ratio,
        "max_opening_share": opening_share,
        "passed": (
            len(suitable) >= gate["min_suitable"]
            and len(dev_rows) >= gate["min_suitable_dev"]
            and all(per_medium[medium] >= gate["min_suitable_train_per_medium"] for medium in ("blog", "linkedin", "x"))
            and gate["median_word_ratio"][0] <= ratio <= gate["median_word_ratio"][1]
            and opening_share <= gate["max_rewrite_opening_share"]
        ),
    }
    (EXP / "metrics/train_gate.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    if not decision["passed"]:
        print(json.dumps(decision, indent=2))
        return
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts = []
    labels = []
    groups = []
    for row in train_rows:
        texts.extend([row["authentic_text"], row["rewrite_text"]])
        labels.extend([1, 0])
        groups.extend([row["group_id"], row["group_id"]])
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2)
    features = vectorizer.fit_transform(texts)
    model = LogisticRegression(C=1.0, solver="liblinear", class_weight="balanced", max_iter=200, random_state=20261117)
    model.fit(features, labels)
    dev_text = []
    dev_gold = []
    dev_meta = []
    for row in dev_rows:
        dev_text.extend([row["authentic_text"], row["rewrite_text"]])
        dev_gold.extend([1, 0])
        dev_meta.extend([row, row])
    predicted = model.predict(vectorizer.transform(dev_text)).tolist()
    by_medium = {}
    for medium in ("blog", "linkedin", "x"):
        index = [i for i, row in enumerate(dev_meta) if row["medium"] == medium]
        if not index:
            continue
        by_medium[medium] = {
            "n_texts": len(index),
            "balanced_accuracy": balanced_accuracy([dev_gold[i] for i in index], [predicted[i] for i in index]),
        }
    report = {
        "accuracy": sum(pred == gold for pred, gold in zip(predicted, dev_gold)) / len(dev_gold),
        "balanced_accuracy": balanced_accuracy(dev_gold, predicted),
        "bootstrap_balanced_accuracy": bootstrap(dev_gold, predicted),
        "by_medium": by_medium,
        "n_train_pairs": len(train_rows),
        "n_dev_pairs": len(dev_rows),
        "hyperparameters": {"ngram_range": [1, 2], "max_features": 20000, "min_df": 2, "C": 1.0, "solver": "liblinear"},
    }
    (EXP / "metrics/discriminator.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
