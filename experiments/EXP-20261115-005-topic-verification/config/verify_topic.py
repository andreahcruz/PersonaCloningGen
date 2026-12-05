"""Independent check of a proposed topic against the original post.

The same local model may be used as the topic generator. Its verdict is a
filter, not ground truth. Author text is not modified.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request

VERSION = "topic-verify-v1"
PRIMARY_MODEL = "qwen2.5:32b"
OLLAMA = "http://127.0.0.1:11434/api/chat"
DECISIONS = {"ACCEPT", "REJECT", "NEEDS_HUMAN_REVIEW"}
BLOCKING = {
    "unsupported_fact",
    "negation_reversal",
    "comparison_reversal",
    "causal_reversal",
    "stance_stronger_than_post",
    "answer_leak",
    "advertisement",
    "event_listing",
    "job_listing",
    "link_pointer",
}
PROMPT = """You check a proposed writing topic against the original post. Do not rewrite the post or the topic.

Return JSON with these keys only:
- decision: ACCEPT, REJECT, or NEEDS_HUMAN_REVIEW
- reasons: an array of short codes from the allowed list
- note: one sentence

Allowed reason codes:
supported, unsupported_fact, negation_reversal, comparison_reversal, causal_reversal, stance_stronger_than_post, answer_leak, not_a_user_topic, advertisement, event_listing, job_listing, link_pointer, too_vague, uncertain

Rules:
- ACCEPT when the topic names a subject the post is actually about, a user could type that subject before reading the post, and the topic does not take a side the post does not take.
- A neutral subject is acceptable. The topic does not need to carry the author's advice.
- REJECT a comparison that points the wrong way. If the post says slower, less, or behind, the topic must not say faster, more, or ahead.
- REJECT a dropped or flipped negation. If the post says not to do something, or that something is unnecessary, the topic must not describe doing that thing as the subject.
- REJECT a causal or role reversal. If the post says one thing causes or constrains another, the topic must not swap them.
- REJECT a topic that states the post's proposal, recommendation, or punch line. Naming the decision is fine. Stating which choice to make is an answer leak. If the topic repeats a concrete rule the post recommends, such as requiring a particular group to approve something, that is answer_leak. A broader subject such as how people are selected is acceptable.
- REJECT a topic that names a different measure from the post. If the post is about holding cash, the topic must not say the subject is maintaining or growing revenue. That is unsupported_fact, not a paraphrase.
- REJECT a topic that adds a company, number, or claim the post does not support.
- REJECT when the post is a job advertisement, an event schedule or speaker list, a signup or ticket pitch, or a link with no argument of its own.
- Use NEEDS_HUMAN_REVIEW when the topic might be fair but you cannot confirm the polarity, or when it is too vague to tell.
- Do not ACCEPT when you are unsure. Prefer NEEDS_HUMAN_REVIEW over a contradictory label.
"""


def prompt_sha() -> str:
    return hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()


def ollama(post: str, topic: str, model: str = PRIMARY_MODEL) -> dict:
    user = f"TOPIC: {topic}\n\nPOST:\n{post}"
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": 0, "num_predict": 220},
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": user},
        ],
    }
    request = urllib.request.Request(
        OLLAMA,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = json.loads(response.read().decode("utf-8"))
    parsed = json.loads(body["message"]["content"])
    return {"parsed": parsed, "raw": body["message"]["content"], "model": body.get("model", model)}


def normalize(parsed: dict | None) -> dict:
    parsed = parsed or {}
    reasons = parsed.get("reasons") or []
    if isinstance(reasons, str):
        reasons = [reasons]
    reasons = [str(item) for item in reasons]
    decision = str(parsed.get("decision") or "").upper()
    if decision not in DECISIONS:
        decision = "NEEDS_HUMAN_REVIEW"
        reasons = reasons or ["uncertain"]
    if decision == "ACCEPT" and any(reason in BLOCKING for reason in reasons):
        decision = "REJECT"
    return {
        "verifier_version": VERSION,
        "verifier_decision": decision,
        "verifier_reasons": reasons,
        "verifier_note": str(parsed.get("note") or ""),
        "training_candidate": decision == "ACCEPT",
    }
