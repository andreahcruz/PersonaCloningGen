"""Bounded topic repair. At most two revisions. No vote, and no relaxed retry."""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP5 = ROOT / "experiments/EXP-20261115-005-topic-verification/config"
EXP4 = ROOT / "experiments/EXP-20261115-004-social-label-readiness/config"
sys.path.insert(0, str(EXP4))
sys.path.insert(0, str(EXP5))

import label_social_v4 as generator  # noqa: E402
from classify_content import classify  # noqa: E402
from verify_topic import PROMPT as VERIFY_PROMPT  # noqa: E402
from verify_topic import normalize  # noqa: E402

from deterministic import content_reasons, topic_reasons  # noqa: E402
from taxonomy import CONTENT_CLASS_REASONS, route  # noqa: E402

OLLAMA = "http://127.0.0.1:11434/api/chat"
GENERATOR_MODEL = "qwen2.5:32b"
VERIFIER_MODEL = "qwen2.5:14b"
MAX_REPAIRS = 2

REPAIR_PROMPT = """You revise one writing topic. The post is the authentic target. Do not rewrite the post.

Return JSON with these keys only:
- topic: a short noun phrase, or null
- abstain: true when you cannot state a fair topic

Correct only the problem named in the feedback.
- Keep the subject the post is about.
- Do not flip a negation, a comparison, a cause, or a stance.
- Do not add a company, number, or claim the post does not contain.
- Do not put the post's recommendation, rule, or punch line in the topic.
- A person should be able to type the topic before reading the post.
- Use 3 to 12 words. Prefer a neutral subject.
- If you cannot do that, set topic to null and abstain to true.
"""


def prompt_sha() -> str:
    return hashlib.sha256(REPAIR_PROMPT.encode("utf-8")).hexdigest()


def chat(model: str, system: str, user: str, num_predict: int) -> dict:
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": 0, "num_predict": num_predict},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    started = time.perf_counter()
    request = urllib.request.Request(
        OLLAMA,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = json.loads(response.read().decode("utf-8"))
    elapsed = int((time.perf_counter() - started) * 1000)
    raw = body["message"]["content"]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {}
    return {"parsed": parsed, "raw": raw, "model": body.get("model", model), "elapsed_ms": elapsed}


def verify_topic(post: str, topic: str) -> dict:
    result = chat(VERIFIER_MODEL, VERIFY_PROMPT, f"TOPIC: {topic}\n\nPOST:\n{post}", 220)
    verdict = normalize(result["parsed"])
    verdict["model"] = result["model"]
    verdict["elapsed_ms"] = result["elapsed_ms"]
    return verdict


def repair_topic(post: str, previous: str, reasons: list[str], note: str) -> dict:
    feedback = ", ".join(reasons) or "uncertain"
    user = f"FEEDBACK: {feedback}\nNOTE: {note}\nPREVIOUS TOPIC: {previous}\n\nPOST:\n{post}"
    result = chat(GENERATOR_MODEL, REPAIR_PROMPT, user, 180)
    parsed = result["parsed"] or {}
    topic = parsed.get("topic")
    if not isinstance(topic, str):
        topic = ""
    return {
        "topic": topic.strip().rstrip("."),
        "abstain": bool(parsed.get("abstain")) or not topic.strip(),
        "model": result["model"],
        "elapsed_ms": result["elapsed_ms"],
    }


def inspect(post: str, topic: str, content: dict) -> dict:
    reasons = []
    class_reason = CONTENT_CLASS_REASONS.get(content["content_class"])
    if class_reason:
        if content["content_class"] == "ambiguous" and content.get("reject_reason") == "insufficient_context":
            class_reason = "insufficient_context"
        elif content["content_class"] == "ambiguous" and content.get("reject_reason") == "third_party_quotation":
            class_reason = "third_party_quotation"
        reasons.append(class_reason)
    reasons.extend(content_reasons(post))
    if reasons:
        return {
            "stage_reasons": list(dict.fromkeys(reasons)),
            "route": "reject",
            "verifier_decision": None,
            "verifier_reasons": [],
            "verifier_note": "",
            "model": None,
            "elapsed_ms": 0,
            "called_model": False,
        }
    reasons.extend(topic_reasons(topic, post))
    verdict = verify_topic(post, topic)
    reasons.extend(verdict["verifier_reasons"])
    unique = list(dict.fromkeys(reasons))
    if route(unique) == "reject":
        decision_route = "reject"
    elif verdict["verifier_decision"] != "ACCEPT" or route(unique) == "repair":
        decision_route = "repair"
    else:
        decision_route = "accept"
    return {
        "stage_reasons": unique,
        "route": decision_route,
        "verifier_decision": verdict["verifier_decision"],
        "verifier_reasons": verdict["verifier_reasons"],
        "verifier_note": verdict["verifier_note"],
        "model": verdict["model"],
        "elapsed_ms": verdict["elapsed_ms"],
        "called_model": True,
    }


def decide(post: str, topic: str, meta: dict | None = None) -> dict:
    content = classify(post, meta or {})
    attempts = []
    current = (topic or "").strip()
    seen = []
    repairs = 0
    total_ms = 0
    model_calls = 0
    final = "ABSTAIN_UNCERTAIN"
    while True:
        checked = inspect(post, current, content)
        total_ms += checked["elapsed_ms"]
        model_calls += int(checked["called_model"])
        attempts.append({"topic": current, "repairs_before": repairs, **checked})
        if checked["route"] == "accept" and current:
            final = "AUTO_ACCEPT"
            break
        if checked["route"] == "reject":
            final = "AUTO_REJECT"
            break
        if repairs >= MAX_REPAIRS:
            final = "ABSTAIN_UNCERTAIN"
            break
        feedback = checked
        produced = False
        while repairs < MAX_REPAIRS and not produced:
            seen.append(current)
            revised = repair_topic(post, current or topic or "", feedback["stage_reasons"], feedback["verifier_note"])
            total_ms += revised["elapsed_ms"]
            model_calls += 1
            repairs += 1
            attempts[-1]["repair_elapsed_ms"] = revised["elapsed_ms"]
            attempts[-1]["repair_model"] = revised["model"]
            candidate = revised["topic"]
            gated = generator.apply_label(post, content, {"topic": candidate, "abstain": revised["abstain"]})
            if gated.get("topic_accept") and candidate not in seen:
                current = gated["topic"]
                produced = True
            else:
                attempts.append({
                    "topic": candidate,
                    "repairs_before": repairs,
                    "stage_reasons": [gated.get("abstain_rule") or "repair_unchanged"],
                    "route": "repair",
                    "verifier_decision": None,
                    "verifier_reasons": [],
                    "verifier_note": "The repair did not produce a new usable topic.",
                    "model": revised["model"],
                    "elapsed_ms": 0,
                    "called_model": False,
                })
        if not produced:
            final = "ABSTAIN_UNCERTAIN"
            break
    post_block = (not content["style_eligible"]) or bool(content_reasons(post)) or bool(CONTENT_CLASS_REASONS.get(content["content_class"]))
    style_suitable = not post_block
    return {
        "content_class": content["content_class"],
        "style_eligible": content["style_eligible"],
        "topic_eligible": content["topic_eligible"],
        "style_suitable": style_suitable,
        "topic_suitable": final == "AUTO_ACCEPT",
        "final_decision": final,
        "human_approved": False,
        "final_topic": current if final == "AUTO_ACCEPT" else None,
        "repair_count": repairs,
        "model_calls": model_calls,
        "elapsed_ms": total_ms,
        "attempts": attempts,
        "generator_model": GENERATOR_MODEL,
        "verifier_model": VERIFIER_MODEL,
        "repair_prompt_sha256": prompt_sha(),
        "verifier_prompt_sha256": hashlib.sha256(VERIFY_PROMPT.encode("utf-8")).hexdigest(),
    }
