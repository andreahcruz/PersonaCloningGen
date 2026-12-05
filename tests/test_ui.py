"""Drive the real Streamlit script with Streamlit's AppTest and check what the user sees."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

import generate  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "user_interface.py")


@pytest.fixture
def app(monkeypatch):
    # CHROMA_USE_HTTP skips the local-index existence check; Ollama's model list is stubbed
    # so the sidebar does not try the network.
    monkeypatch.setenv("CHROMA_USE_HTTP", "true")
    monkeypatch.setattr("requests.get", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("no ollama")))
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def _fill_and_generate(at, backend="Ollama legacy"):
    at.sidebar.selectbox[0].set_value(backend).run()
    at.sidebar.text_input[0].set_value("Hiring a VP Sales")
    at.sidebar.text_input[1].set_value("B2B founders")
    at.sidebar.text_input[2].set_value("one takeaway")
    generate_btn = next(b for b in at.sidebar.button if b.label == "Generate historical comparison")
    generate_btn.click().run()
    return at


def test_typed_error_shows_the_message_and_the_fix(app, monkeypatch):
    def fail(**kwargs):
        raise generate.OllamaUnavailableError("Cannot connect to Ollama at http://x.", hint="Start it with `ollama serve`.")

    monkeypatch.setattr(generate, "run_rag_pipeline", fail)
    at = _fill_and_generate(app)
    assert any("Cannot connect to Ollama" in e.value for e in at.error)
    assert any("ollama serve" in i.value for i in at.info)


def test_unexpected_error_is_shown_without_crashing_and_logged(app, monkeypatch, caplog):
    def fail(**kwargs):
        raise KeyError("surprise")

    monkeypatch.setattr(generate, "run_rag_pipeline", fail)
    at = _fill_and_generate(app)
    assert any("Unexpected error" in e.value for e in at.error)
    assert any("docker compose logs streamlit" in i.value for i in at.info)
    assert any(r.exc_info for r in caplog.records if r.name == "lemkin.ui")


def test_successful_generation_shows_the_draft(app, monkeypatch):
    monkeypatch.setattr(generate, "run_rag_pipeline", lambda **kw: "A short, clear draft.")
    at = _fill_and_generate(app)
    assert not at.error
    assert any("A short, clear draft." in m.value for m in at.markdown)
    assert any("Ollama legacy" in c.value for c in at.caption)


def test_checkpoint_backend_shows_the_adapter_draft(app, monkeypatch):
    def fake(**kwargs):
        assert kwargs["backend"] == "Checkpoint 250 QLoRA"
        assert kwargs["budget"] == "october"
        return {
            "draft": "A checkpoint 250 draft.",
            "is_checkpoint_250": True,
            "backend": "checkpoint_250_qlora",
            "adapter_sha256": "11af8df6",
            "ollama_model": None,
            "stop_reason": "eos",
            "validation_status": ["validated_october_one_line"],
        }

    monkeypatch.setattr("host_finetune.demo_backend.run_selected", fake)
    at = _fill_and_generate(app, backend="Checkpoint 250 QLoRA")
    assert not at.error
    assert any("A checkpoint 250 draft." in m.value for m in at.markdown)
    assert any("checkpoint 250" in c.value for c in at.caption)


def test_production_toggle_keeps_the_draft(app, monkeypatch):
    calls = []
    lookups = []

    def generate(medium, user_request, *, seed=42):
        calls.append((medium, user_request, seed))
        return {
            "draft": "A Joint735 draft.",
            "medium": medium,
            "request": user_request,
            "seed": seed,
            "validation": {
                "notes": ["Heuristic warning, not a verified factual assessment."],
                "words": 3,
                "characters": 18,
                "platform_limit": None,
                "platform_compliant": True,
                "incomplete_ending": False,
                "repetition_warning": False,
                "potential_missing_supplied_quantities": [],
                "potential_unsupported_quantities": [],
            },
        }

    def lookup(query):
        lookups.append(query)
        return {
            "available": True,
            "disclaimer": (
                "Related passages are retrieved independently for reference. "
                "They do not verify the generated draft, and factual claims may require independent verification."
            ),
            "passages": [{
                "title": "A neighboring post",
                "source_id": "train_1",
                "link": None,
                "date": None,
                "excerpt": "A retrieved passage about hiring.",
            }],
            "injected_into_prompt": False,
        }

    monkeypatch.setattr("host_finetune.production_writer.run_production_generation", generate)
    monkeypatch.setattr("host_finetune.related_sources.retrieve_related_sources", lookup)
    app.text_area[0].set_value("Write about hiring.").run()
    next(button for button in app.button if button.label == "Generate").click().run()
    assert calls == [("blog", "Write about hiring.", 42)]
    assert any("A Joint735 draft." in area.value for area in app.text_area)
    app.checkbox[0].set_value(True).run()
    assert calls == [("blog", "Write about hiring.", 42)]
    assert lookups == ["Write about hiring."]
    assert any("A Joint735 draft." in area.value for area in app.text_area)
    assert any("not a citation" in caption.value for caption in app.caption)
    app.checkbox[0].set_value(False).run()
    assert calls == [("blog", "Write about hiring.", 42)]
    assert not any("A retrieved passage about hiring." in getattr(item, "value", "") for item in app.text)


def test_system_check_button_reports_each_check(app, monkeypatch):
    monkeypatch.setattr(
        generate, "check_dependencies",
        lambda *a, **k: [("ollama", False, "cannot reach http://x"), ("persona profile", True, "data/persona_profile.json")],
    )
    check_btn = next(b for b in app.sidebar.button if b.label == "Run system check")
    at = check_btn.click().run()
    assert any("ollama: cannot reach" in e.value for e in at.error)
    assert any("persona profile" in s.value for s in at.success)
