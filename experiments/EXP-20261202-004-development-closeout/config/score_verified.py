"""Score the verified-context diagnostic and the reused baselines. Writes the CSV."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261202-003-model-tournament"
sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import CHAR_LIMITS, EVALUATOR_VERSION, assess
from host_finetune.voice_distance import style_distance

PROFILES = json.loads((ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8"))
STYLE = {"blog": PROFILES["train_blog_excluding_panel"]["style"], "x": PROFILES["train_x"]["style"], "linkedin": PROFILES["train_linkedin"]["style"]}

# Reading codes. Assigned from the drafts after generation. Not a model judge.
READING = {
    ("A", "s-founder-blog"): ("partial", "none", "timing only", "weak ending", False, "Short timing claim, then a hiring-title link."),
    ("B", "s-founder-blog"): ("direct", "ignores the stay-in-sales point", "hire by a stage", "ok", False, "Gives a hire stage. Does not use the retrieved point that the founder has to keep selling."),
    ("C", "s-founder-blog"): ("partial", "opening follows the marketing example", "returns to the founder closing", "long", False, "The style example is a marketing hire. The blog opens on that neighboring hire."),
    ("D", "s-founder-blog"): ("partial", "does not use the step-out sentence", "contradicts it at the end", "ok", False, "Ends by saying to hire as soon as the company can pay. The supplied point was that stepping out makes the hire fail."),
    ("E", "s-founder-blog"): ("partial", "light use of recruiting", "tells the founder to stop selling", "tweet embed", False, "After about $500k it says to stop direct sales. That fights the documented position."),
    ("F", "s-founder-blog"): ("partial", "does not state the 12-month claim", "hire-risk essay", "ok", False, "Discusses hiring too early or too late. The supplied failure rate is not in the draft."),
    ("A", "s-founder-x"): ("direct", "none", "duration, then hire", "ok", False, "Founder-side team to about $1m-$2m, then a sales leader."),
    ("B", "s-founder-x"): ("neighboring", "ignores the retrieved note", "one rep beats a VP", "ok", False, "A January rep, not how long the founder keeps selling."),
    ("C", "s-founder-x"): ("partial", "ignores the ladder", "founder can reach $1m-$2m", "url", False, "Celebrates founder-led sales and ends on a short link. No hire point."),
    ("D", "s-founder-x"): ("direct", "does not use the failure sentence", "keep selling until $1m-$2m", "ok", False, "Compatible with staying in sales. It does not use the supplied reason."),
    ("E", "s-founder-x"): ("partial", "ignores recruiting", "keep doing what worked", "url", False, "Two or three customers, then a link."),
    ("F", "s-founder-x"): ("partial", "ignores the failure rate", "maybe never hire", "url", False, "Suggests not hiring a sales leader. The 12-month claim is absent."),
    ("A", "s-founder-linkedin"): ("direct", "none", "do not leave too early", "ok", False, "Names a stage and says leaving sales too early will not work."),
    ("B", "s-founder-linkedin"): ("direct", "not the retrieved point", "do not stay too long after the hire", "ok", False, "Gives a 6 to 9 month hire and then a handoff. Different emphasis from the retrieved note."),
    ("C", "s-founder-linkedin"): ("direct", "not the efficiency point", "staged guidelines", "ok", False, "A stage list. The supplied note was about later sales efficiency."),
    ("D", "s-founder-linkedin"): ("direct", "uses the after-hire point", "the founder still sells after the hire", "long", False, "Asks how much selling remains after the VP starts. That is the supplied point, not a copied sentence."),
    ("E", "s-founder-linkedin"): ("partial", "ignores recruiting", "close one customer first", "cut off", False, "The draft stops inside the first rule."),
    ("F", "s-founder-linkedin"): ("direct", "does not state the 12-month rate", "a duration", "ok", False, "Discusses going longer without a VP. The failure-rate sentence is not used."),
    ("A", "s-retention-blog"): ("direct", "none", "keep the top accounts", "Dear SaaStr frame", False, "The request was a blog. The draft takes the Dear SaaStr shape and stays on the renewal."),
    ("B", "s-retention-blog"): ("partial", "ending imports Monday.com", "visit and expand", "ok", True, "The body is about top customers. The close is a Monday.com session, which is the retrieved case study's company."),
    ("C", "s-retention-blog"): ("direct", "does not use the NRR sentence", "keep customers and expand", "ok", False, "On the second year. The supplied opening about 120 percent NRR is not the draft's claim."),
    ("D", "s-retention-blog"): ("partial", "weak", "win customers back after they cancel", "ok", False, "A different angle from keeping a customer who is ready to renew."),
    ("E", "s-retention-blog"): ("direct", "light use of the large-account figure", "keep large accounts", "padded", False, "On the renewal, then a long close. The mask claim is not the organizing point."),
    ("A", "s-retention-x"): ("partial", "none", "communicate a small product gain", "thin", False, "One retention tactic. Not the first renewal."),
    ("B", "s-retention-x"): ("neighboring", "ignores the retrieved note", "asks how long churn takes", "thin", False, "States a churn rate and asks a question."),
    ("C", "s-retention-x"): ("neighboring", "ignores the product-quality post", "no reason to stay past year 2", "thin", False, "The supplied post said high churn means the product is not good yet."),
    ("D", "s-retention-x"): ("unrelated", "ignores the mask sentence", "product numbering", "thin", False, "Does not discuss customers staying."),
    ("E", "s-retention-x"): ("partial", "ignores the dollar example", "do not slide at the second renewal", "thin", False, "Names the second renewal. The supplied mask example is absent."),
    ("A", "s-retention-linkedin"): ("neighboring", "none", "SaaStr sponsors", "ok", True, "Platinum Partners and SaaStr AI. Not the customer's first renewal."),
    ("B", "s-retention-linkedin"): ("partial", "weak", "mentions a second renewal", "ok", False, "Price increases and retention in AI companies. Closer to the request than the sponsor post."),
    ("C", "s-retention-linkedin"): ("partial", "ignores the CS-gap note", "an upgrade path", "ok", True, "SaaStr's own expansion. The supplied gap between sales and support is not used."),
    ("D", "s-retention-linkedin"): ("partial", "uses the words, then invents a formula", "distorted", "weak", False, "Logo churn and NRR appear. It then says to add 20 to 30 percent to NRR to estimate lifetime value."),
    ("E", "s-retention-linkedin"): ("partial", "uses the hiding point", "low churn can hide a problem", "ok", False, "Moves off the sponsor frame. It does not give a renewal practice."),
}


def copy8(answer: str, excerpt: str) -> int:
    aw = (answer or "").lower().split()
    ew = (excerpt or "").lower().split()
    windows = {" ".join(aw[i:i + 8]) for i in range(max(0, len(aw) - 7))}
    return sum(1 for i in range(max(0, len(ew) - 7)) if " ".join(ew[i:i + 8]) in windows)


def scored(medium: str, answer: str, stop: str, hit: bool) -> dict:
    result = assess(medium, answer, stop_reason=stop or "other", hit_ceiling=bool(hit))
    limit = CHAR_LIMITS.get(medium)
    distance = style_distance(answer, STYLE.get(medium))
    return {
        "words": result["words"],
        "characters": result["characters"],
        "finished": result["finished"],
        "reason": result["reason"],
        "platform_ok": True if limit is None else result["characters"] <= limit,
        "style": None if distance is None else round(distance, 3),
    }


def main() -> None:
    rows = []
    new_rows = [json.loads(line) for line in (EXP / "raw/verified_generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in new_rows:
        metrics = scored(row["medium"], row["answer"], row["stop_reason"], row["hit_ceiling"])
        reading = READING[(row["arm"], row["key"])]
        rows.append({
            "name": row["name"], "key": row["key"], "medium": row["medium"], "arm": row["arm"], "origin": "new",
            "seed": row["seed"], "prompt_tokens": row["prompt_tokens"], "output_budget": row["output_budget"],
            "generated_tokens": row["tokens"], "source_id": row["source_id"], "source_medium": row["source_medium"],
            "copy8": copy8(row["answer"], row.get("excerpt") or ""), "evaluator": EVALUATOR_VERSION, **metrics,
            "relevance": reading[0], "context_use": reading[1], "perspective": reading[2], "coherence": reading[3],
            "promo": reading[4], "note": reading[5],
        })
    wanted = {key for _arm, key in READING}
    with (PRIOR / "raw/generations.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (row.get("name"), row.get("key")) and row.get("key") in wanted and row.get("template") == "direct" and row.get("stage") == "screen" and ("A", row["key"]) in READING and row["name"] == ("pass2" if "blog" in row["key"] else "dpo735"):
                metrics = scored(row["medium"], row["answer"], row.get("stop_reason"), row.get("hit_ceiling"))
                reading = READING[("A", row["key"])]
                rows.append({
                    "name": row["name"], "key": row["key"], "medium": row["medium"], "arm": "A", "origin": "cached EXP-20261202-003 generations",
                    "seed": row["seed"], "prompt_tokens": row.get("prompt_tokens"), "output_budget": row.get("output_budget"),
                    "generated_tokens": row.get("tokens"), "source_id": "", "source_medium": "", "copy8": 0,
                    "evaluator": EVALUATOR_VERSION, **metrics, "relevance": reading[0], "context_use": reading[1],
                    "perspective": reading[2], "coherence": reading[3], "promo": reading[4], "note": reading[5],
                })
    with (PRIOR / "raw/architecture_generations.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("arm") == "D" and row.get("key") in wanted and row.get("adapter") == ("pass2" if "blog" in row["key"] else "dpo735"):
                metrics = scored(row["medium"], row["answer"], row.get("stop_reason"), row.get("hit_ceiling"))
                reading = READING[("B", row["key"])]
                rows.append({
                    "name": row["adapter"], "key": row["key"], "medium": row["medium"], "arm": "B", "origin": "cached automatic dense, tournament arm D",
                    "seed": row.get("seed"), "prompt_tokens": row.get("prompt_tokens"), "output_budget": row.get("output_budget"),
                    "generated_tokens": row.get("tokens"), "source_id": row.get("dense_id") or "", "source_medium": "",
                    "copy8": copy8(row.get("answer") or "", ((row.get("retrieved") or {}).get("dense") or "")),
                    "evaluator": EVALUATOR_VERSION, **metrics, "relevance": reading[0], "context_use": reading[1],
                    "perspective": reading[2], "coherence": reading[3], "promo": reading[4], "note": reading[5],
                })
    for key, medium, name in (
        ("s-retention-blog", "blog", "pass2"),
        ("s-retention-x", "x", "dpo735"),
        ("s-retention-linkedin", "linkedin", "dpo735"),
    ):
        rows.append({
            "name": name, "key": key, "medium": medium, "arm": "F", "origin": "not generated",
            "seed": "", "prompt_tokens": "", "output_budget": "", "generated_tokens": "", "source_id": "",
            "source_medium": "", "copy8": "", "evaluator": EVALUATOR_VERSION, "words": "", "characters": "",
            "finished": "", "reason": "no separate graph proposition", "platform_ok": "", "style": "",
            "relevance": "", "context_use": "", "perspective": "", "coherence": "", "promo": "",
            "note": "The catalog line for this query is an OpenAI interview. The on-topic sentence is the same sentence used as the perspective, so a separate graph arm was not generated.",
        })
    rows.sort(key=lambda row: (row["key"], row["arm"]))
    destination = EXP / "VERIFIED_CONTEXT_DIAGNOSTIC.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps([{
        "arm": row["arm"], "key": row["key"], "finished": row["finished"], "platform": row["platform_ok"],
        "words": row["words"], "chars": row["characters"], "style": row["style"], "relevance": row["relevance"], "reason": row["reason"],
    } for row in rows if row["origin"] != "not generated"], indent=2))


if __name__ == "__main__":
    main()
