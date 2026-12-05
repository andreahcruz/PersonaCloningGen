"""Production Joint735 contract. No model load and no live retrieval."""
import json
from pathlib import Path

import pytest

from host_finetune.output_validation import validate_draft
from host_finetune.production_writer import (
    BOS_ID,
    EXPECTED_DIRECTORY_HASH,
    FORBIDDEN_STOP_ID,
    MAX_NEW_TOKENS,
    STOP_IDS,
    TEMPERATURE,
    TOP_P,
    REPETITION_PENALTY,
    TOTAL_SEQUENCE_LIMIT,
    ProductionContractError,
    encode_single_bos,
    generation_call,
    prepare_generation,
    production_messages,
    run_production_generation,
    stop_ids,
)
from host_finetune.related_sources import (
    DISCLAIMER,
    NO_RELEVANT_SOURCE,
    apply_source_display,
    present_related_sources,
    retrieve_related_sources,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = json.loads(
    (ROOT / "experiments/EXP-20261204-006-joint735-hybrid-benchmark/config/generation_contract.json").read_text(
        encoding="utf-8"
    )
)


class SingleBos:
    eos_token_id = 128009

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, return_tensors=None):
        assert tokenize is True
        assert add_generation_prompt is True
        blob = messages[0]["content"] + "\n" + messages[1]["content"]
        return {"input_ids": [[BOS_ID] + [20 + (index % 50) for index, _char in enumerate(blob)]]}


class DoubleBos(SingleBos):
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, return_tensors=None):
        ids = super().apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt)
        ids["input_ids"][0] = [BOS_ID] + ids["input_ids"][0]
        return ids


class ForbiddenEos:
    eos_token_id = FORBIDDEN_STOP_ID

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, return_tensors=None):
        return {"input_ids": [[BOS_ID, 11, 12]]}


def test_medium_routing_and_prompt_have_no_context():
    blog = production_messages("blog", "Write about hiring a VP Sales.")
    linkedin = production_messages("LinkedIn", "Write a LinkedIn post about quotas.")
    tweet = production_messages("x", "Write an X post about churn.")
    assert blog[0]["content"] == "Medium: blog."
    assert linkedin[0]["content"] == "Medium: linkedin. Do not exceed 3000 characters."
    assert tweet[0]["content"] == "Medium: x. Do not exceed 280 characters."
    assert blog[1]["content"] == "Write about hiring a VP Sales."
    with pytest.raises(ProductionContractError):
        production_messages("youtube", "a talk")
    with pytest.raises(TypeError):
        prepare_generation("blog", "Write about hiring.", dense=True)


def test_generation_parameters_match_the_deployed_contract():
    plan = prepare_generation("blog", "Write about hiring a VP Sales.", seed=42)
    assert plan["temperature"] == TEMPERATURE == CONTRACT["temperature"]
    assert plan["top_p"] == TOP_P == CONTRACT["top_p"]
    assert plan["repetition_penalty"] == REPETITION_PENALTY == CONTRACT["repetition_penalty"]
    assert plan["stop_ids"] == CONTRACT["eos_token_ids"] == list(STOP_IDS)
    assert FORBIDDEN_STOP_ID == CONTRACT["excluded_stop_id"]
    assert FORBIDDEN_STOP_ID not in plan["stop_ids"]
    assert plan["bos_count_required"] == CONTRACT["bos_count_required"] == 1
    assert plan["total_sequence_limit"] == CONTRACT["total_sequence_limit"] == TOTAL_SEQUENCE_LIMIT
    assert plan["max_new_tokens_ceiling"] == CONTRACT["max_new_tokens"]["blog"] == MAX_NEW_TOKENS["blog"]
    assert MAX_NEW_TOKENS["linkedin"] == CONTRACT["max_new_tokens"]["linkedin"]
    assert MAX_NEW_TOKENS["x"] == CONTRACT["max_new_tokens"]["x"]
    assert plan["context"] == {
        "dense_rag_prompt_injection": False,
        "lightrag_prompt_injection": False,
        "style_exemplars": False,
        "persona_profiles": False,
        "detailed_format_guidance": False,
        "personarag": False,
    }
    assert plan["backend"]["chat_template"] == "apply_chat_template tokenize=True add_generation_prompt=True"
    assert plan["backend"]["context_injection"] is False
    assert EXPECTED_DIRECTORY_HASH.startswith("f3495d989133f530")


def test_single_bos_and_stop_ids():
    messages = production_messages("x", "Write an X post about churn.")
    encoded = encode_single_bos(SingleBos(), messages)
    assert encoded["bos_count"] == 1
    assert encoded["input_ids"][0] == BOS_ID
    with pytest.raises(ProductionContractError, match="single-BOS"):
        encode_single_bos(DoubleBos(), messages)
    call = generation_call(prepare_generation("linkedin", "Write about quotas.", seed=7), SingleBos())
    assert call["eos_token_id"] == [128001, 128009]
    assert call["temperature"] == 0.7
    assert call["top_p"] == 0.9
    assert call["repetition_penalty"] == 1.15
    assert call["max_new_tokens"] == 768
    assert call["seed"] == 7
    assert FORBIDDEN_STOP_ID not in call["eos_token_id"]
    with pytest.raises(ProductionContractError, match="128008"):
        stop_ids(ForbiddenEos())


def test_context_text_is_not_injected_and_sources_do_not_change_the_draft():
    request = "Write about hiring a VP Sales in 2026."
    excerpt = "The hiring plan for a VP Sales starts with a written scorecard and a ninety day ramp."
    hits = [{
        "id": "train_62",
        "row_id": 62,
        "text": excerpt,
        "medium": "blog",
        "title": "Hiring a VP Sales",
        "url": "https://example.test/hiring",
        "date": "2024-01-02",
    }]
    seen = []

    def generator(plan):
        seen.append(plan)
        assert excerpt not in json.dumps(plan["messages"])
        assert plan["context"]["dense_rag_prompt_injection"] is False
        return {"text": "Hire the operator who has carried a quota.", "stop_reason": "eos", "hit_ceiling": False, "bos_count": 1}

    first = run_production_generation("blog", request, seed=42, generator=generator)
    second = run_production_generation("blog", request, seed=42, generator=generator)
    sources = retrieve_related_sources(request, retriever=lambda _request: hits)
    hidden = apply_source_display(first["draft"], False, sources)
    shown = apply_source_display(first["draft"], True, sources)
    assert first["draft"] == second["draft"] == hidden["draft"] == shown["draft"]
    assert first["messages"] == second["messages"]
    assert first["seed"] == second["seed"] == 42
    assert first["related_sources_injected"] is False
    assert shown["related_sources"]["injected_into_prompt"] is False
    assert shown["related_sources"]["passages"][0]["excerpt"] == excerpt
    assert shown["related_sources"]["passages"][0]["citation_for_draft"] is False
    assert shown["related_sources"]["passages"][0]["support_established"] is False
    assert excerpt not in json.dumps(first["messages"])
    assert len(seen) == 2
    assert seen[0]["messages"] == seen[1]["messages"]


def test_unrelated_hits_are_not_shown_as_evidence():
    sources = present_related_sources(
        "Write about fundraising.",
        [{"id": "train_9", "text": "A completely different note about office snacks and furniture."}],
    )
    assert sources["available"] is False
    assert sources["message"] == NO_RELEVANT_SOURCE
    assert sources["passages"] == []
    assert sources["disclaimer"] == DISCLAIMER
    assert "grounding" not in sources["disclaimer"].casefold() or "do not verify" in sources["disclaimer"]


def test_output_validation_warns_without_rewriting():
    request = "Use only this supplied fact: Northwind Analytics is at $4 million ARR."
    draft = "Northwind should hire faster. The team is at $40 million ARR and " + ("growth " * 29) + "growth."
    report = validate_draft("blog", draft, request, hit_ceiling=False, stop_reason="eos")
    assert report["heuristic"] is True
    assert report["verified_factual_assessment"] is False
    assert report["draft_rewritten"] is False
    assert report["words"] > 0
    assert report["characters"] == len(draft.rstrip())
    assert any(item["value"].startswith("$4") for item in report["potential_missing_supplied_quantities"])
    assert report["potential_unsupported_quantities"]
    tweet = "Hire slow"
    short = validate_draft("x", "x" * 300, "Write an X post.", stop_reason="length", hit_ceiling=True)
    assert short["platform_compliant"] is False
    assert short["platform_limit"] == 280
    assert short["incomplete_ending"] is True
    linkedin = validate_draft("linkedin", "A finished post about quotas and hiring. " * 20, "Write about quotas.")
    assert linkedin["platform_compliant"] is True
