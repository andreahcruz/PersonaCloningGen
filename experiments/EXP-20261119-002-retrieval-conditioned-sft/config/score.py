"""Score generations. October style code is called, not edited."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261119-001-adapter-retrieval-crossover/config"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PRIOR))

from eval_tools.bootstrap_ci import summarize_paired  # noqa: E402
from eval_tools.voice_fixed import fixed_length_distance  # noqa: E402
from host_finetune.voice_distance import (  # noqa: E402
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    reference_profile,
    style_distance,
)
from prepare import CLEAN, LEDGER, MONEY_RE, TRAIN_BLOG, EXEC, score_draft, read_jsonl, words  # noqa: E402

HYP = re.compile(r"\b(?:suppose|imagine|let's say|lets say|for example|say)\b", re.I)


def load_cleaned() -> dict[int, dict]:
    rows = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if line.strip():
                rows[index] = json.loads(line)
    return rows


def per_thousand(count: int, n_words: int) -> float | None:
    if n_words <= 0:
        return None
    return round(1000 * count / n_words, 3)


def hypothetical_money(text: str) -> int:
    count = 0
    for match in MONEY_RE.finditer(text or ""):
        window = text[max(0, match.start() - 120) : match.start()]
        if HYP.search(window):
            count += 1
    return count


def sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"[.!?]+", text or "") if part.strip()]


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "dev"
    topics = [row for row in read_jsonl(EXP / "FROZEN_EVALUATION_TOPICS.jsonl") if row["stage"] == stage]
    notes = {row["prompt_id"]: row for row in read_jsonl(EXP / "FROZEN_EVAL_NOTES.jsonl")}
    drafts = [row for row in read_jsonl(EXP / "raw" / "generations.jsonl") if row.get("stage") == stage and "answer" in row]
    cleaned = load_cleaned()
    ledger = read_jsonl(LEDGER)
    line_of = {row["id"]: row for row in ledger if row.get("source") == "blog"}
    held = {row["id"] for row in read_jsonl(EXP / "FROZEN_EVALUATION_TOPICS.jsonl")}
    train_groups = set()
    for row in read_jsonl(EXEC)[:4000]:
        if row.get("group_id"):
            train_groups.add(row["group_id"])
    for row in read_jsonl(TRAIN_BLOG):
        if row.get("group_id"):
            train_groups.add(row["group_id"])
    grouped = {"dear_saastr": [], "conventional": []}
    for row in ledger:
        if row.get("source") != "blog" or row.get("split") != "validation" or row.get("disposition") != "admitted":
            continue
        if row["id"] in held or row.get("group_id") in train_groups or not row.get("source_line"):
            continue
        article = cleaned[int(row["source_line"])]
        title = article.get("title") or ""
        kind = "dear_saastr" if title.lower().startswith("dear saastr") else "conventional"
        grouped[kind].append(article.get("content") or "")
    profiles = {
        key: {
            "style": reference_profile(texts, STYLE_FEATURE_NAMES),
            "perspective": reference_profile(texts, PERSPECTIVE_FEATURE_NAMES),
            "n": len(texts),
        }
        for key, texts in grouped.items()
        if texts
    }
    scored = []
    for draft in drafts:
        ev = notes.get(draft["prompt_id"], {})
        ev_text = "\n".join(hit["text"] for hit in ev.get("hits") or []) if draft["condition"] == "p2" else ""
        diagnostic = score_draft(draft["answer"], draft["title"], ev_text, "")
        profile = profiles[draft["stratum"]]
        fixed200, _ = fixed_length_distance(draft["answer"], 200, lambda text: style_distance(text, profile["style"]))
        fixed400, _ = fixed_length_distance(draft["answer"], 400, lambda text: style_distance(text, profile["style"]))
        n_words = diagnostic["words"]
        sents = sentences(draft["answer"])
        lengths = [len(words(part)) for part in sents]
        hyp = hypothetical_money(draft["answer"])
        scored.append({
            "arm": draft["arm"],
            "condition": draft["condition"],
            "prompt_id": draft["prompt_id"],
            "stratum": draft["stratum"],
            "stop_reason": draft.get("stop_reason"),
            "tokens": draft.get("generated_tokens_including_stop"),
            "full_style": style_distance(draft["answer"], profile["style"]),
            "fixed_200_style": fixed200,
            "fixed_400_style": fixed400 if n_words >= 400 else None,
            "perspective": style_distance(draft["answer"], profile["perspective"]),
            "words": n_words,
            "sentences": len(sents),
            "mean_sentence_words": round(sum(lengths) / len(lengths), 2) if lengths else None,
            "hypothetical_money": hyp,
            "money_per_1000": per_thousand(max(0, diagnostic["unsupported_money"] - hyp), n_words),
            "urls_per_1000": per_thousand(diagnostic["unsupported_urls"], n_words),
            "names_per_1000": per_thousand(diagnostic["unsupported_name_spans"], n_words),
            "copy_per_1000": per_thousand(diagnostic["copied_evidence_12grams"], n_words),
            **diagnostic,
        })
    out = EXP / "metrics" / f"{stage}_scored.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    by = {(row["arm"], row["condition"], row["prompt_id"]): row for row in scored}
    contrasts = []

    def paired(left_key, right_key, metric: str, stratum: str | None = None):
        diffs = []
        for topic in topics:
            if stratum and topic["stratum"] != stratum:
                continue
            left = by.get((left_key[0], left_key[1], topic["prompt_id"]))
            right = by.get((right_key[0], right_key[1], topic["prompt_id"]))
            if not left or not right or left.get(metric) is None or right.get(metric) is None:
                continue
            diffs.append(right[metric] - left[metric])
        if not diffs:
            return
        contrasts.append({
            "left": f"{left_key[0]}|{left_key[1]}",
            "right": f"{right_key[0]}|{right_key[1]}",
            "metric": metric,
            "stratum": stratum or "all",
            **summarize_paired(diffs, seed=298),
        })

    metrics = ["full_style", "fixed_200_style", "fixed_400_style", "perspective", "words", "unsupported_money", "copied_evidence_12grams", "money_per_1000"]
    arms = ["checkpoint_250", "arm_a", "arm_b"]
    for metric in metrics:
        paired(("arm_a", "p2"), ("arm_b", "p2"), metric)
        paired(("checkpoint_250", "p0"), ("arm_a", "p0"), metric)
        paired(("checkpoint_250", "p0"), ("arm_b", "p0"), metric)
        paired(("checkpoint_250", "p2"), ("arm_b", "p2"), metric)
        for arm in arms:
            paired((arm, "p0"), (arm, "p1"), metric)
            paired((arm, "p1"), (arm, "p2"), metric)
        for stratum in ("dear_saastr", "conventional"):
            paired(("arm_a", "p2"), ("arm_b", "p2"), metric, stratum)
    means = defaultdict(list)
    for row in scored:
        means[(row["arm"], row["condition"], row["stratum"])].append(row)
    summary = {}
    for key, rows in sorted(means.items()):
        def avg(name, rows=rows):
            values = [row[name] for row in rows if row.get(name) is not None]
            return round(sum(values) / len(values), 4) if values else None
        summary["|".join(key)] = {
            "n": len(rows),
            "full_style": avg("full_style"),
            "fixed_200_style": avg("fixed_200_style"),
            "fixed_400_style": avg("fixed_400_style"),
            "fixed_400_n": sum(row.get("fixed_400_style") is not None for row in rows),
            "perspective": avg("perspective"),
            "words": avg("words"),
            "sentences": avg("sentences"),
            "unsupported_money": avg("unsupported_money"),
            "money_per_1000": avg("money_per_1000"),
            "copied_evidence_12grams": avg("copied_evidence_12grams"),
            "unsupported_urls": avg("unsupported_urls"),
            "eos_rate": round(sum(row["stop_reason"] == "eos" for row in rows) / len(rows), 4),
        }
    payload = {"profiles": {key: value["n"] for key, value in profiles.items()}, "means": summary, "contrasts": contrasts}
    (EXP / "metrics" / f"{stage}_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
