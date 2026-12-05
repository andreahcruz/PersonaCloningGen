"""Render generator-context.v1 for training and inference.

Optional sections are omitted when empty. Style examples are not placed in
the evidence section.
"""
from __future__ import annotations


def _section(title: str, body: str) -> str:
    text = (body or "").strip()
    if not text:
        return ""
    return f"{title}\n{text}"


def optional_medium_payload(medium: str, request: str) -> dict:
    """Optional format guidance through generator-context.v1.

    The returned payload has no factual evidence and no required facts.
    Training and inference both call render() on this payload.
    """
    from host_finetune.medium_guidance import assemble, profile_fields

    fields = profile_fields(medium)
    contract = {"medium": fields["medium"]}
    if fields["platform_char_limit"]:
        contract["character_limit"] = fields["platform_char_limit"]
    return {
        "schema": "generator-context.v1",
        "request": (request or "").strip(),
        "medium_contract": contract,
        "persona_guidance": assemble(medium),
    }


def required_fact_payload(medium: str, request: str, amounts: list[str]) -> dict:
    """Evaluation payload. Not used for the matched optional-context pair."""
    payload = optional_medium_payload(medium, request)
    payload["required_facts"] = [
        {"entity": "supplied figure", "value": amount, "source_id": "development-benchmark"}
        for amount in amounts
    ]
    payload["persona_guidance"] = ""
    return payload


def render(payload: dict) -> list[dict]:
    if payload.get("schema") != "generator-context.v1":
        raise ValueError("schema must be generator-context.v1")
    request = (payload.get("request") or "").strip()
    if not request:
        raise ValueError("request is required")
    contract = payload.get("medium_contract") or {}
    medium = (contract.get("medium") or "").strip()
    if not medium:
        raise ValueError("medium_contract.medium is required")
    system_parts = []
    guidance = _section("Persona guidance. This is not a factual source.", payload.get("persona_guidance") or "")
    if guidance:
        system_parts.append(guidance)
    style_lines = []
    for example in payload.get("style_examples") or []:
        text = (example.get("text") or "").strip()
        if not text:
            continue
        source = example.get("source_id") or "unspecified"
        style_lines.append(f"Source {source}. Do not copy this demonstration and do not treat it as a fact.\n{text}")
    if style_lines:
        system_parts.append("Style examples\n" + "\n\n".join(style_lines))
    evidence_lines = []
    for item in payload.get("factual_evidence") or []:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        evidence_lines.append(
            f"Source {item.get('source_id') or 'unspecified'}; date {item.get('date') or 'unspecified'}; role {item.get('role') or 'optional'}.\n{text}"
        )
    if evidence_lines:
        system_parts.append("Factual evidence. Rewrite it. Do not copy eight consecutive source words.\n" + "\n\n".join(evidence_lines))
    perspective_lines = []
    for item in payload.get("author_perspectives") or []:
        text = (item.get("text") or "").strip()
        if text:
            perspective_lines.append(f"Source {item.get('source_id') or 'unspecified'}. Documented statement, not a new belief.\n{text}")
    if perspective_lines:
        system_parts.append("Documented author perspectives\n" + "\n\n".join(perspective_lines))
    graph_lines = []
    for item in payload.get("graph_propositions") or []:
        text = (item.get("text") or "").strip()
        if text:
            graph_lines.append(f"Source {item.get('source_id') or 'unspecified'}.\n{text}")
    if graph_lines:
        system_parts.append("Graph propositions\n" + "\n\n".join(graph_lines))
    required = payload.get("required_facts") or []
    optional = payload.get("optional_facts") or []
    missing = payload.get("missing_information") or []
    fact_lines = []
    for item in required:
        fact_lines.append(f"Required. {item.get('entity') or 'value'}: {item.get('value')}. Source {item.get('source_id') or 'supplied'}.")
    for item in optional:
        fact_lines.append(f"Optional. {item.get('entity') or 'value'}: {item.get('value')}. Source {item.get('source_id') or 'supplied'}.")
    for item in missing:
        fact_lines.append(f"Missing. {item.get('item') or item}. Do not invent it.")
    if fact_lines:
        system_parts.append("Fact contract\n" + "\n".join(fact_lines))
    limit = contract.get("character_limit")
    contract_line = f"Medium: {medium}."
    if limit:
        contract_line += f" Do not exceed {limit} characters."
    system_parts.append(contract_line)
    messages = []
    if system_parts:
        messages.append({"role": "system", "content": "\n\n".join(system_parts)})
    messages.append({"role": "user", "content": request})
    return messages
