"""Backend selection. No model load."""
from pathlib import Path

import pytest

from host_finetune.checkpoint250_pipeline import PipelineError
from host_finetune.demo_backend import (
    UI_CHECKPOINT,
    DemoError,
    medium_for_app_format,
    preflight_checkpoint,
    run_selected,
    ui_backend_id,
)


def test_checkpoint_is_the_named_backend_and_ollama_is_not():
    assert ui_backend_id(UI_CHECKPOINT) == "checkpoint250"
    assert ui_backend_id("Ollama legacy") == "ollama"
    info = preflight_checkpoint()
    assert info["is_checkpoint_250"] is True
    assert info["adapter_sha256"].startswith("11af8df6")
    assert "Ollama" not in info["base_model_snapshot"]


def test_missing_snapshot_is_a_useful_error(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        "host_finetune.demo_backend.base_model_snapshot",
        lambda: str(tmp_path / "missing-snapshot"),
    )
    monkeypatch.setattr("host_finetune.demo_backend.verify_checkpoint", lambda: "11af8df6")
    with pytest.raises(DemoError, match="not on disk"):
        preflight_checkpoint()


def test_youtube_is_rejected_for_checkpoint_250():
    with pytest.raises(DemoError, match="youtube_script"):
        medium_for_app_format("youtube_script")


def test_ollama_result_is_not_labeled_checkpoint_250(monkeypatch):
    monkeypatch.setattr("generate.run_rag_pipeline", lambda **kwargs: "legacy draft")
    result = run_selected("ollama", format_name="blog_draft", topic="pricing", gen_model="lemkin-relabel")
    assert result["draft"] == "legacy draft"
    assert result["is_checkpoint_250"] is False
    assert result["ollama_model"] == "lemkin-relabel"
    assert "not checkpoint 250" in result["note"]


def test_checkpoint_load_error_is_not_swallowed(monkeypatch):
    monkeypatch.setattr(
        "host_finetune.demo_backend.generate",
        lambda request, retriever=None: (_ for _ in ()).throw(PipelineError("base snapshot missing")),
    )
    with pytest.raises(DemoError, match="base snapshot missing"):
        run_selected("checkpoint250", format_name="blog_draft", topic="pricing", budget="october")
