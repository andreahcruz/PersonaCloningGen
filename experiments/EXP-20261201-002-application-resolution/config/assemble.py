"""Compact context assembly. Ranks slots and records what was kept."""
from __future__ import annotations

def words(text: str, limit: int) -> str:
    parts = (text or "").split()
    if len(parts) <= limit:
        return " ".join(parts)
    return " ".join(parts[:limit]).rstrip(".,;:") + " ..."


def grams(text: str) -> tuple:
    return tuple(text.casefold().split()[:8])


def dedupe(slots: list[dict]) -> list[dict]:
    seen = set()
    kept = []
    for slot in slots:
        fresh = []
        dropped = 0
        for paragraph in [part.strip() for part in slot["text"].split("\n") if part.strip()]:
            key = grams(paragraph)
            if len(key) >= 8 and key in seen:
                dropped += 1
                continue
            if len(key) >= 8:
                seen.add(key)
            fresh.append(paragraph)
        if not fresh:
            slot = {**slot, "text": "", "deduped_lines": dropped, "included": False, "drop_reason": "duplicate"}
            kept.append(slot)
            continue
        kept.append({**slot, "text": "\n".join(fresh), "deduped_lines": dropped})
    return kept


def fit(slots: list[dict], counter, budget: int, instruction: str) -> dict:
    """Drop the lowest-priority included slot until the rendered prompt fits."""
    ordered = [slot for slot in slots if slot.get("text")]
    dropped = []
    while True:
        body = "\n\n".join(slot["text"] for slot in ordered).strip()
        messages = [{"role": "user", "content": instruction}] if not body else [
            {"role": "system", "content": body},
            {"role": "user", "content": instruction},
        ]
        count = counter(messages)
        if count <= budget or not ordered:
            break
        victim = ordered.pop()
        if victim.get("required"):
            ordered.append(victim)
            break
        dropped.append(victim["name"])
    body = "\n\n".join(slot["text"] for slot in ordered).strip()
    messages = [{"role": "user", "content": instruction}] if not body else [
        {"role": "system", "content": body},
        {"role": "user", "content": instruction},
    ]
    names = {slot["name"] for slot in ordered}
    record = []
    for slot in slots:
        record.append({
            "name": slot["name"],
            "purpose": slot.get("purpose"),
            "provenance": slot.get("provenance"),
            "included": slot["name"] in names and bool(slot.get("text")),
            "drop_reason": None if slot["name"] in names else ("budget" if slot["name"] in dropped else slot.get("drop_reason")),
            "words": len((slot.get("text") or "").split()),
            "required": bool(slot.get("required")),
        })
    return {"messages": messages, "slots": record, "dropped": dropped, "prompt_tokens": counter(messages)}
