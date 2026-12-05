import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
base_rows = {
    json.loads(line)["id"]: json.loads(line)
    for line in (EXP / "raw" / "base_generations.jsonl").read_text(encoding="utf-8").splitlines()
}
ckpt_rows = {
    json.loads(line)["id"]: json.loads(line)
    for line in (ROOT / "experiments/EXP-20261121-003-end-to-end-readiness/raw/production_generations.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
}
metrics = {
    (row["id"], row["arm"]): row
    for row in json.loads((EXP / "metrics" / "existing_distances.json").read_text(encoding="utf-8"))["rows"]
}
notes = {
    "dear-revops": (
        "The base draft answers the $4M question with one consistent “it depends” list. "
        "Its examples are hypothetical role lists, not a narrated deal. "
        "“In my experience” and “as we've seen many startups” are generic first person, and it misspells the salutation “Dear SaaSstr.” "
        "The register stays a numbered advisory post and ends by asking readers what they do.\n\n"
        "Checkpoint 250 sounds closer to a Dear SaaStr reply, and its style distance is lower, but the argument does not stay one argument. "
        "Before the broken “updated version of here” note it tells the company to wait until about $5M ARR. "
        "After the note it says not to hire a VP of Sales before $1M ARR. "
        "That is a contradiction, not a second way of stating the same recommendation. "
        "The Salesforce compensation anecdote is unsupported first person. "
        "The close points at “the session below” and there is no session."
    ),
    "dear-usage": (
        "The base draft answers the title, stays on pros and cons, and signs the post “Jason.” "
        "Expensify and Adaptive Insights are offered as examples; Adaptive Insights is described as usage-based while the same sentence says it charges by users and plan scope. "
        "That example does not carry the claim. The coffee aside and the signature are generic blog furniture. "
        "The existing sentence-final check is false.\n\n"
        "Checkpoint 250 opens in the short reply voice, then switches into a seven-heading general memo, then returns to Twilio, Datadog, and a base-plus-usage close. "
        "The memo is a register change. The Twilio and Datadog examples do connect to usage pricing. "
        "The draft does not contradict itself the way article 1 does. "
        "Style distance is lower for checkpoint 250. Topic coverage is higher for the base draft on this title."
    ),
    "procurement": (
        "The base draft keeps one claim: a procurement review matters more than a demo. "
        "The supporting list is generic social proof, not a procurement event. "
        "It says the writer scaled “my own company (Salesforce.com).” "
        "That is an unsupported first-person identity, and it is not Jason Lemkin’s. "
        "The close restates the title.\n\n"
        "Checkpoint 250 also starts on demos versus procurement, then tells a $20M / $400K story that changes who “we” is: a founder who never ran procurement, then a vendor who both closed and lost the deal. "
        "That is an observable break in perspective. "
        "The final moral is a clean sentence attached to a story that does not stay consistent. "
        "Style distance is lower for checkpoint 250. Coherence is not."
    ),
    "second-product": (
        "The base draft answers with a “renewal window,” but it uses renewal to mean product maturation, not a customer renewal that no longer needs the founder. "
        "That is a different recommendation from the title, not a self-contradiction. "
        "The example is explicitly hypothetical. The close asks for comments.\n\n"
        "Checkpoint 250 states the wait-for-renewal rule, then tells a CEO-replacement story about a marketing-automation company. "
        "The story is about investors removing a CEO, not about a first product renewing without the founder, so the example does not carry the rule. "
        "It ends on a title, “When To Give Up On Your First Startup,” and a parenthetical. "
        "The existing sentence-final check is false for checkpoint 250 and true for the base draft."
    ),
}
order = ["dear-revops", "dear-usage", "procurement", "second-product"]
parts = [
    "# Side-by-side articles",
    "",
    "Checkpoint 250 texts are the saved production drafts. The base texts were generated for this comparison with no adapter. Distances use the existing October functions on these four drafts. They are not October-panel results and they are not a paired significance test. Lower style and perspective distance is closer to the validation reference profile.",
    "",
]
for number, draft_id in enumerate(order, start=1):
    base = base_rows[draft_id]
    ckpt = ckpt_rows[draft_id]
    topic = base["instruction"].split("about: ", 1)[1]
    left = metrics[(draft_id, "base")]
    right = metrics[(draft_id, "checkpoint_250")]
    parts.extend(
        [
            f"## {number}. {topic}",
            "",
            f"Prompt seed {base['seed']}. Cap 2,008. Retrieval off.",
            "",
            "### Base model",
            "",
            f"Stop `{base['stop_reason']}`, {base['generated_tokens_including_stop']} tokens including the stop token. Sentence-final: {left['sentence_final']}.",
            "",
            base["answer"],
            "",
            "### Checkpoint 250",
            "",
            f"Stop `{ckpt['stop_reason']}`, {ckpt['generated_tokens_including_stop']} tokens including the stop token. Sentence-final: {right['sentence_final']}.",
            "",
            ckpt["answer"],
            "",
            "### Existing diagnostics",
            "",
            f"Stratum `{left['stratum']}`, reference posts {left['reference_n']}.",
            "",
            "| Diagnostic | Base | Checkpoint 250 |",
            "|---|---:|---:|",
            f"| Full-draft style distance | {left['full_style']:.3f} | {right['full_style']:.3f} |",
            f"| Fixed 200-word style distance | {left['fixed_200_style']:.3f} | {right['fixed_200_style']:.3f} |",
            f"| Perspective distance | {left['perspective']:.3f} | {right['perspective']:.3f} |",
            f"| Topic coverage | {left['topic_coverage']:.3f} | {right['topic_coverage']:.3f} |",
            f"| Repetition | {left['repetition']:.3f} | {right['repetition']:.3f} |",
            "",
            "Citation-flag counts are zero on both arms. A source-article 8-gram comparison does not apply: these prompts are not corpus articles.",
            "",
            "### Qualitative reading",
            "",
            notes[draft_id],
            "",
        ]
    )
out = EXP / "SIDE_BY_SIDE_ARTICLES.md"
text = "\n".join(parts)
out.write_text(text, encoding="utf-8")
for draft_id in order:
    if base_rows[draft_id]["answer"] not in text or ckpt_rows[draft_id]["answer"] not in text:
        raise SystemExit(f"missing article {draft_id}")
print("chars", len(text))
