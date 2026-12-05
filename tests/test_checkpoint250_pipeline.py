"""Checkpoint-250 prompt, hash, and option checks. No model load."""
from pathlib import Path

import pytest

from host_finetune import checkpoint250_pipeline as pipeline
from host_finetune.checkpoint250_pipeline import (
    CHECKPOINT,
    EXPECTED_SHA256,
    ONE_LINE,
    PipelineError,
    assert_context_fits,
    output_budget,
    verify_checkpoint,
)


def test_default_blog_prompt_is_the_one_line_instruction():
    rendered = pipeline.render_instruction(pipeline.GenerationRequest(topic="pricing"))
    assert rendered["instruction"] == "Write a blog post in the style of Jason Lemkin about: pricing"
    assert rendered["retrieval"] == "off"
    assert rendered["persona"] is False
    assert rendered["format_spec"] is False
    assert rendered["temperature"] == 0.7
    assert rendered["top_p"] == 0.9
    assert rendered["repetition_penalty"] == 1.15
    assert rendered["max_new_tokens"] == 768
    assert rendered["backend"] == "checkpoint_250_qlora"
    assert rendered["ollama_demo"] is False
    assert rendered["validation_status"] == ["validated_october_one_line"]


def test_options_are_independent():
    persona = pipeline.render_instruction(
        pipeline.GenerationRequest(topic="pricing", persona=True, persona_text="Direct operator voice.")
    )
    spec = pipeline.render_instruction(
        pipeline.GenerationRequest(topic="pricing", format_spec=True, format_text="Use three sections.")
    )
    dense = pipeline.render_instruction(
        pipeline.GenerationRequest(topic="pricing", dense=True, excerpts=["A train-owned fact."])
    )
    graph = pipeline.render_instruction(
        pipeline.GenerationRequest(topic="pricing", lightrag=True, excerpts=["A graph fact."])
    )
    assert "Direct operator voice." in persona["instruction"]
    assert "Factual excerpts" not in persona["instruction"]
    assert "Use three sections." in spec["instruction"]
    assert "Direct operator voice." not in spec["instruction"]
    assert "A train-owned fact." in dense["instruction"]
    assert "Structured persona profile" not in dense["instruction"]
    assert dense["retrieval"] == "dense"
    assert graph["retrieval"] == "lightrag"
    assert "A graph fact." in graph["instruction"]
    assert "persona_profile_not_validated" in persona["validation_status"]
    assert "format_spec_not_validated" in spec["validation_status"]
    assert "dense_retrieval_scored_not_selected" in dense["validation_status"]
    assert "lightrag_not_validated_for_checkpoint_250" in graph["validation_status"]


def test_social_formats_are_labeled_unvalidated():
    linkedin = pipeline.render_instruction(pipeline.GenerationRequest(topic="quota", medium="linkedin"))
    x_post = pipeline.render_instruction(pipeline.GenerationRequest(topic="quota", medium="x"))
    assert linkedin["instruction"] == ONE_LINE["linkedin"].format(topic="quota")
    assert x_post["validation_status"] == ["scored_length_not_validated"]
    assert linkedin["validation_status"] == ["scored_completion_not_validated"]
    assert linkedin["max_new_tokens"] == 320
    assert x_post["max_new_tokens"] == 160


def test_both_retrieval_sources_are_refused():
    with pytest.raises(PipelineError, match="not both"):
        pipeline.render_instruction(
            pipeline.GenerationRequest(topic="pricing", dense=True, lightrag=True, excerpts=["x"])
        )


def test_retrieval_without_excerpts_is_refused():
    with pytest.raises(PipelineError, match="no excerpts"):
        pipeline.render_instruction(pipeline.GenerationRequest(topic="pricing", dense=True))


def test_context_budget_is_not_truncated():
    with pytest.raises(PipelineError, match="was not truncated"):
        assert_context_fits(4000, 768, 4096)


def test_checkpoint_hash_and_ollama_refusal(tmp_path: Path):
    assert verify_checkpoint() == EXPECTED_SHA256
    assert CHECKPOINT.name == "checkpoint-250"
    fake = tmp_path / "llama3.1"
    fake.mkdir()
    with pytest.raises(PipelineError, match="Ollama"):
        verify_checkpoint(fake)


def test_production_budget_is_labeled():
    rendered = pipeline.render_instruction(pipeline.GenerationRequest(topic="pricing", budget="production"))
    assert rendered["max_new_tokens"] == 2008
    assert "production_budget_not_the_october_selector" in rendered["validation_status"]
    assert output_budget(pipeline.GenerationRequest(topic="pricing", max_new_tokens=8)) == 8


def test_generate_refuses_retrieval_without_a_retriever():
    with pytest.raises(PipelineError, match="no retriever"):
        pipeline.generate(pipeline.GenerationRequest(topic="pricing", dense=True))
