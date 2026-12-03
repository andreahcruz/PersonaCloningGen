from __future__ import annotations

import json

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("starlette")
from fastapi.testclient import TestClient

from backend import main


def test_persona_exposes_active_profile(monkeypatch, tmp_path):
    persona = tmp_path / "persona_profile.json"
    persona.write_text('{"meta": {"source": "Jason Lemkin — operator voice"}}', encoding="utf-8")
    monkeypatch.setattr(main, "PERSONA_PATH", persona)
    monkeypatch.setattr(main, "summarize_persona", lambda *_: "Direct, concrete founder advice.")

    response = TestClient(main.app).get("/persona")

    assert response.status_code == 200
    assert response.json() == {
        "name": "Jason Lemkin",
        "source": "Jason Lemkin — operator voice",
        "summary": "Direct, concrete founder advice.",
    }


def test_persona_reports_invalid_profile(monkeypatch, tmp_path):
    persona = tmp_path / "persona_profile.json"
    persona.write_text("not-json", encoding="utf-8")
    monkeypatch.setattr(main, "PERSONA_PATH", persona)

    response = TestClient(main.app).get("/persona")

    assert response.status_code == 500
    assert "Could not load persona profile" in response.json()["detail"]


def test_evaluation_returns_versioned_manifest(monkeypatch, tmp_path):
    manifest = tmp_path / "batch_results.json"
    manifest.write_text(json.dumps({"version": "test-v1", "groups": [{"id": "rag-v2", "scope": "research-only"}]}), encoding="utf-8")
    monkeypatch.setattr(main, "EVALUATION_RESULTS_PATH", manifest)

    response = TestClient(main.app).get("/evaluation")

    assert response.status_code == 200
    assert response.json()["version"] == "test-v1"
    assert response.json()["groups"][0]["scope"] == "research-only"


def test_evaluation_reports_invalid_manifest(monkeypatch, tmp_path):
    manifest = tmp_path / "batch_results.json"
    manifest.write_text("not-json", encoding="utf-8")
    monkeypatch.setattr(main, "EVALUATION_RESULTS_PATH", manifest)

    response = TestClient(main.app).get("/evaluation")

    assert response.status_code == 500
    assert "invalid or unreadable" in response.json()["detail"]


def test_grammar_filter_keeps_grammar_and_suppresses_style(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "matches": [
                    {
                        "message": "Possible agreement error",
                        "offset": 0,
                        "length": 3,
                        "replacements": [{"value": "are"}],
                        "rule": {"id": "AGREEMENT", "category": {"id": "GRAMMAR"}},
                    },
                    {
                        "message": "Style repetition",
                        "offset": 4,
                        "length": 4,
                        "replacements": [],
                        "rule": {"id": "PHRASE_REPETITION", "category": {"id": "STYLE"}},
                    },
                ]
            }

    monkeypatch.setattr(main.requests, "post", lambda *_args, **_kwargs: FakeResponse())
    response = TestClient(main.app).post("/quality/grammar", json={"text": "are sales sales"})

    assert response.status_code == 200
    assert response.json()["issue_count"] == 1
    assert response.json()["issues"][0]["rule_id"] == "AGREEMENT"


def test_grammar_reports_unavailable_service(monkeypatch):
    monkeypatch.setattr(main.requests, "post", lambda *_args, **_kwargs: (_ for _ in ()).throw(main.requests.Timeout()))

    response = TestClient(main.app).post("/quality/grammar", json={"text": "A complete draft."})

    assert response.status_code == 503
    assert "Grammar service unavailable" in response.json()["detail"]


def test_grammar_rejects_oversized_text():
    response = TestClient(main.app).post("/quality/grammar", json={"text": "a" * 12_001})

    assert response.status_code == 422


def test_draft_checks_are_deterministic_and_scope_evidence_diagnostics():
    request = main.GenerateRequest(
        format="linkedin_post",
        topic="Hiring a first sales leader",
        audience="founders",
        goal="explain the tradeoff",
        cta="none",
        method="qlora",
    )
    echoed = main._draft_checks(
        "Write a LinkedIn post in the style of Jason Lemkin about Hiring a first sales leader.",
        [],
        request,
        "Write a LinkedIn post in the style of Jason Lemkin about Hiring a first sales leader.",
    )

    assert echoed.completion.status == "pass"
    assert echoed.prompt_echo.status == "warn"
    assert echoed.unsupported_numbers.status == "na"
    assert echoed.source_copying.status == "na"

    evidence_request = request.model_copy(update={"method": "personarag"})
    evidence = main._draft_checks(
        "The 25% retention gain comes from keeping customers for longer.",
        [{"chunk_text": "The 20% retention gain comes from keeping customers for longer."}],
        evidence_request,
        "Write a LinkedIn post about retention.",
    )

    assert evidence.unsupported_numbers.status == "warn"
    assert evidence.unsupported_numbers.value == 1
    assert evidence.source_copying.status == "pass"


def test_generate_returns_real_source_metadata(monkeypatch, tmp_path):
    persona = tmp_path / "persona_profile.json"
    persona.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(main, "PERSONA_PATH", persona)
    monkeypatch.setattr(main, "load_format_spec", lambda *_: {"name": "LinkedIn"})
    monkeypatch.setattr(main, "load_persona", lambda *_: {"voice": "direct"})
    monkeypatch.setattr(main, "summarize_persona", lambda *_: "direct")
    monkeypatch.setattr(main, "ollama_embed", lambda *_: [0.1, 0.2])
    monkeypatch.setattr(
        main,
        "retrieve",
        lambda *_: [
            {
                "doc_id": "blog_42",
                "chunk_text": "Series A is the best investment point.",
                "source": "blog",
                "title": "Series A",
                "url": "https://example.test/series-a",
                "date": "2026-01-01",
            },
            {"doc_id": "youtube_7", "chunk_text": "A transcript excerpt.", "source": "youtube_jason"},
        ],
    )
    monkeypatch.setattr(main, "format_context", lambda *_, **__: "context")
    monkeypatch.setattr(main, "build_prompt", lambda *_: "prompt")
    monkeypatch.setattr(main, "ollama_generate", lambda *_, **__: "A grounded draft.")

    response = TestClient(main.app).post(
        "/generate",
        json={
            "format": "linkedin_post",
            "topic": "Series A",
            "audience": "founders",
            "goal": "explain the investment case",
            "k": 2,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["draft"] == "A grounded draft."
    assert body["model"] == "llama3.1"
    assert body["method"] == "personarag"
    assert body["latency_ms"] >= 0
    assert body["request_id"]
    assert body["metrics"] == {
        "word_count": 3,
        "character_count": 17,
        "sentence_count": 1,
        "source_count": 2,
        "source_types": ["blog", "youtube"],
        "scope": "operational",
    }
    assert body["sources"] == [
        {
            "id": "blog_42",
            "text": "Series A is the best investment point.",
            "score": None,
            "source_type": "blog",
            "title": "Series A",
            "url": "https://example.test/series-a",
            "date": "2026-01-01",
        },
        {
            "id": "youtube_7",
            "text": "A transcript excerpt.",
            "score": None,
            "source_type": "youtube",
            "title": None,
            "url": None,
            "date": None,
        },
    ]


def test_dependency_health_is_exposed(monkeypatch):
    monkeypatch.setattr(
        main,
        "check_dependencies",
        lambda *_: [("chroma collection", True, "lemkin_content: 15 chunks")],
    )
    monkeypatch.setattr(
        main.requests,
        "get",
        lambda *_args, **_kwargs: type(
            "Response", (), {"json": lambda self: {"models": [{"name": "lemkin-qlora:latest"}]}}
        )(),
    )

    response = TestClient(main.app).get("/health/dependencies")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": "llama3.1",
        "services": [
            {
                "name": "chroma collection",
                "status": "ok",
                "detail": "lemkin_content: 15 chunks",
            },
            {"name": "qlora model", "status": "ok", "detail": "lemkin-qlora"},
        ],
    }


def test_qlora_generation_bypasses_retrieval(monkeypatch):
    calls = []

    def fake_chat(prompt, _base, model, **kwargs):
        calls.append((prompt, model, kwargs))
        return f"{model}: {prompt}"

    monkeypatch.setattr(main, "load_format_spec", lambda *_: {"output_type": "markdown"})
    monkeypatch.setattr(main, "ollama_chat", fake_chat)
    monkeypatch.setattr(
        main,
        "retrieve",
        lambda *_: pytest.fail("direct QLoRA must not retrieve Chroma source chunks"),
    )
    monkeypatch.setattr(
        main,
        "ollama_embed",
        lambda *_: pytest.fail("direct QLoRA must not embed the content brief"),
    )

    response = TestClient(main.app).post(
        "/generate",
        json={
            "format": "linkedin_post",
            "topic": "Hiring your first salesperson",
            "audience": "B2B SaaS founders",
            "goal": "Share one takeaway",
            "cta": "none",
            "k": 4,
            "method": "qlora",
        },
    )

    assert response.status_code == 200
    body = response.json()
    sentence = (
        "About 80 words. The first line is a claim, not a headline. No hashtags. "
        "Write a LinkedIn post in the style of Jason Lemkin about Hiring your first salesperson."
    )
    assert body["method"] == "qlora"
    assert body["model"] == "lemkin-qlora"
    assert body["sources"] == []
    assert body["metrics"] == {
        "word_count": main._word_count(body["draft"]),
        "character_count": len(body["draft"]),
        "sentence_count": 4,
        "source_count": 0,
        "source_types": [],
        "scope": "operational",
    }
    assert body["draft"] == f"lemkin-qlora: {sentence}"
    assert calls == [
        (
            sentence,
            "lemkin-qlora",
            {
                "options": {
                    "temperature": 0,
                    "seed": 42,
                    "top_p": 0.9,
                    "num_ctx": 4096,
                    "stop": ["<|eot_id|>"],
                    "repeat_penalty": 1.1,
                    "num_predict": 320,
                },
                "keep_alive": 0,
            },
        )
    ]


def test_model_f_generation_uses_lightrag_sources_and_existing_qlora(monkeypatch):
    calls = []

    monkeypatch.setattr(main, "load_format_spec", lambda *_: {"output_type": "markdown"})
    monkeypatch.setattr(
        main,
        "retrieve_model_f",
        lambda *_: [
            {
                "id": "graph_1",
                "chunk_text": "A first sales hire should solve a repeatable problem.",
                "source": "linkedin",
                "title": "First sales hire",
            }
        ],
    )

    def fake_chat(prompt, _base, model, **kwargs):
        calls.append((prompt, model, kwargs))
        return "Hire only after the motion repeats."

    monkeypatch.setattr(main, "ollama_chat", fake_chat)
    response = TestClient(main.app).post(
        "/generate",
        json={
            "format": "linkedin_post",
            "topic": "Hiring your first salesperson",
            "audience": "ignored by Model F",
            "goal": "ignored by Model F",
            "cta": "none",
            "k": 4,
            "method": "model_f",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["method"] == "model_f"
    assert body["model"] == "lemkin-qlora"
    assert body["sources"][0]["id"] == "graph_1"
    assert body["sources"][0]["source_type"] == "linkedin"
    assert "[Source 1] A first sales hire" in calls[0][0]
    assert calls[0][0].endswith(
        "Write a LinkedIn post in the style of Jason Lemkin about Hiring your first salesperson."
    )
    assert calls[0][1] == "lemkin-qlora"
    assert calls[0][2]["options"] == main.direct_qlora_options("linkedin_post")


def test_model_f_status_is_disabled_by_default(monkeypatch):
    monkeypatch.setattr(main, "MODEL_F_ENABLED", False)
    response = TestClient(main.app).get("/model-f/status")
    assert response.status_code == 200
    assert response.json()["available"] is False
    assert response.json()["enabled"] is False


def test_baseline_generation_bypasses_persona_and_retrieval(monkeypatch):
    calls = []

    def fake_generate(prompt, _base, model, **kwargs):
        calls.append((prompt, model, kwargs))
        return f"{model}: {prompt}"

    monkeypatch.setattr(main, "load_format_spec", lambda *_: {"output_type": "markdown"})
    monkeypatch.setattr(main, "load_persona", lambda *_: pytest.fail("baseline must not load a persona profile"))
    monkeypatch.setattr(main, "retrieve", lambda *_: pytest.fail("baseline must not retrieve Chroma chunks"))
    monkeypatch.setattr(main, "ollama_embed", lambda *_: pytest.fail("baseline must not embed a content brief"))
    monkeypatch.setattr(main, "ollama_generate", fake_generate)

    response = TestClient(main.app).post(
        "/generate",
        json={
            "format": "linkedin_post",
            "topic": "Hiring your first salesperson",
            "audience": "B2B SaaS founders",
            "goal": "Share one takeaway",
            "cta": "none",
            "k": 4,
            "method": "baseline",
        },
    )

    assert response.status_code == 200
    prompt = "\n".join(
        [
            "Write a LinkedIn post about: Hiring your first salesperson",
            "Audience: B2B SaaS founders",
            "Goal: Share one takeaway",
            "Call to action: none",
        ]
    )
    assert response.json()["method"] == "baseline"
    assert response.json()["model"] == "llama3.1"
    assert response.json()["sources"] == []
    assert calls == [(prompt, "llama3.1", {"max_tokens": 280})]


@pytest.mark.parametrize(
    ("format_name", "sentence", "max_tokens", "repeat_penalty"),
    [
        (
            "linkedin_post",
            "About 80 words. The first line is a claim, not a headline. No hashtags. "
            "Write a LinkedIn post in the style of Jason Lemkin about Hiring your first salesperson.",
            320,
            1.1,
        ),
        (
            "blog_draft",
            "Write a blog post in the style of Jason Lemkin about Hiring your first salesperson. "
            "Write the post itself in about 250 words, with no title line.",
            500,
            1.1,
        ),
        (
            "x_thread",
            "Write one X post in the style of Jason Lemkin. Exactly 3 sentences, under 60 words, "
            "no headline, and no hashtags. Topic: Hiring your first salesperson",
            120,
            1.1,
        ),
        (
            "youtube_script",
            "Write a spoken talk in the style of Jason Lemkin about Hiring your first salesperson. "
            "Use short spoken sentences to founders, about 160 words, with no title and no headings.",
            400,
            1.15,
        ),
    ],
)
def test_direct_qlora_prompt_matches_kevin_medium_grid(format_name, sentence, max_tokens, repeat_penalty):
    assert main.direct_qlora_prompt(format_name, "Hiring your first salesperson") == sentence
    assert main.DIRECT_QLORA_MAX_TOKENS[format_name] == max_tokens
    assert main.direct_qlora_options(format_name)["repeat_penalty"] == repeat_penalty
    assert main.direct_qlora_options(format_name)["num_predict"] == max_tokens


def _fake_elon_pipeline(tmp_path, monkeypatch, generate_body="raise RuntimeError('x')"):
    import sys

    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "elon_rag.py").write_text(
        "CHROMA_PATH = None\n"
        "def retrieve(query, n_results=5):\n"
        "    return [{'text': 'We will defeat the spam bots &amp; win', 'distance': 0.25,\n"
        "             'metadata': {'source_type': 'tweet', 'source_name': 'Elon Musk tweets', 'url': 'https://t'}},\n"
        "            {'text': 'A podcast passage', 'distance': 0.5,\n"
        "             'metadata': {'source_type': 'interview', 'source_name': 'Lex Fridman #400', 'url': 'https://l'}}][:n_results]\n",
        encoding="utf-8",
    )
    (jobs / "elon_chat.py").write_text(
        "def build_prompt(question, contexts):\n"
        "    return question + str(len(contexts))\n"
        f"def generate(prompt, base_url, model):\n    {generate_body}\n",
        encoding="utf-8",
    )
    index = tmp_path / "chroma_elon"
    index.mkdir()
    (index / "chroma.sqlite3").write_bytes(b"fake index")
    for name in ("elon_rag", "elon_chat"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(main, "ELON_JOBS_DIR", jobs)
    monkeypatch.setattr(main, "ELON_CHROMA_PATH", str(index))
    monkeypatch.setattr(main, "_ELON_CHROMA_READY", None)
    monkeypatch.setattr(main, "ELON_GEN_MODEL", "test-model")


def test_ask_returns_answer_and_mapped_sources(monkeypatch, tmp_path):
    _fake_elon_pipeline(tmp_path, monkeypatch, "return 'Answer [Source 1].'")

    response = TestClient(main.app).post(
        "/ask", json={"persona": "elon_musk", "question": "Spam bots?", "k": 2, "style": "report"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Answer [Source 1]."
    assert body["style"] == "report"
    assert body["model"] == "test-model"
    assert [s["source_type"] for s in body["sources"]] == ["x", "interview"]
    assert body["sources"][0]["score"] == 0.75
    assert body["sources"][0]["text"] == "We will defeat the spam bots & win"          # HTML codes decoded
    assert body["sources"][0]["title"] == "Elon Musk tweets" and body["sources"][0]["url"] == "https://t"
    assert isinstance(body["latency_ms"], int)


def test_ask_reports_missing_pipeline(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ELON_JOBS_DIR", tmp_path / "missing")

    response = TestClient(main.app).post("/ask", json={"persona": "elon_musk", "question": "Hi", "k": 2})

    assert response.status_code == 503
    assert "pipeline not found" in response.json()["detail"]


def test_ask_reports_model_failure(monkeypatch, tmp_path):
    _fake_elon_pipeline(tmp_path, monkeypatch, "raise RuntimeError('Ollama returned an empty response.')")

    response = TestClient(main.app).post(
        "/ask", json={"persona": "elon_musk", "question": "Hi", "k": 2, "style": "report"}
    )

    assert response.status_code == 502
    assert "empty response" in response.json()["detail"]


def test_ask_rejects_unknown_persona_and_empty_question(monkeypatch, tmp_path):
    _fake_elon_pipeline(tmp_path, monkeypatch, "return 'ok'")
    client = TestClient(main.app)

    assert client.post("/ask", json={"persona": "lemkin", "question": "Hi"}).status_code == 422
    assert client.post("/ask", json={"persona": "elon_musk", "question": ""}).status_code == 422


def test_ask_interview_answers_in_first_person_from_passages_only(monkeypatch, tmp_path):
    _fake_elon_pipeline(tmp_path, monkeypatch, "raise AssertionError('interview must not use the report prompt')")
    sent = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": "We will defeat the spam bots or die trying."}

    def fake_post(url, json, timeout):
        sent.update(url=url, body=json)
        return FakeResponse()

    monkeypatch.setattr(main.requests, "post", fake_post)

    response = TestClient(main.app).post("/ask", json={"persona": "elon_musk", "question": "Spam bots?", "k": 2})

    assert response.status_code == 200
    body = response.json()
    assert body["style"] == "interview"
    assert body["answer"] == "We will defeat the spam bots or die trying."
    prompt = sent["body"]["prompt"]
    assert sent["url"].endswith("/api/generate") and sent["body"]["model"] == "test-model"
    assert sent["body"]["options"]["temperature"] <= 0.5
    assert "first person" in prompt and "Do not invent" in prompt
    assert "- We will defeat the spam bots & win" in prompt and "(Lex Fridman #400) A podcast passage" in prompt
    assert prompt.rstrip().endswith("Interviewer: Spam bots?\nElon:")


def test_ask_uses_a_copy_of_the_index_and_reports_a_missing_one(monkeypatch, tmp_path):
    import sys

    _fake_elon_pipeline(tmp_path, monkeypatch, "return 'ok'")
    client = TestClient(main.app)
    assert client.post("/ask", json={"persona": "elon_musk", "question": "Hi", "style": "report"}).status_code == 200
    used = sys.modules["elon_rag"].CHROMA_PATH
    assert used != tmp_path / "chroma_elon" and (used / "chroma.sqlite3").read_bytes() == b"fake index"

    monkeypatch.setattr(main, "ELON_CHROMA_PATH", str(tmp_path / "missing"))
    monkeypatch.setattr(main, "_ELON_CHROMA_READY", None)
    response = client.post("/ask", json={"persona": "elon_musk", "question": "Hi", "style": "report"})
    assert response.status_code == 503 and "index not found" in response.json()["detail"]


def test_elon_pipeline_is_found_in_the_repo_without_settings():
    assert (main.ELON_JOBS_DIR / "elon_rag.py").exists() and (main.ELON_JOBS_DIR / "elon_chat.py").exists()


class _FakeServerResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


def test_ask_uses_trained_musk_model_when_model_server_is_set(monkeypatch, tmp_path):
    _fake_elon_pipeline(tmp_path, monkeypatch, "raise AssertionError('Ollama must not be called')")
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        return _FakeServerResponse({"answer": "Mars is life insurance for consciousness.", "model": "Llama 3.1 8B + Musk SFT adapter"})

    monkeypatch.setattr(main, "MODEL_SERVER_URL", "https://demo.example")
    monkeypatch.setattr(main.requests, "post", fake_post)
    response = TestClient(main.app).post("/ask", json={"persona": "elon_musk", "question": "Why Mars?", "k": 2})

    assert response.status_code == 200
    body = response.json()
    assert calls == [("https://demo.example/elon", {"question": "Why Mars?", "kind": "interview", "model": "sft"})]
    assert body["method"] == "sft"
    assert body["answer"] == "Mars is life insurance for consciousness."
    assert body["answer_source"] == "trained_model" and "Musk SFT" in body["model"]
    assert [s["source_type"] for s in body["sources"]] == ["x", "interview"]     # real passages still shown


def test_ask_without_model_server_keeps_retrieval_prompt_path(monkeypatch, tmp_path):
    _fake_elon_pipeline(tmp_path, monkeypatch, "return 'Answer.'")
    monkeypatch.setattr(main, "MODEL_SERVER_URL", "")
    response = TestClient(main.app).post("/ask", json={"persona": "elon_musk", "question": "Spam bots?", "k": 2, "style": "report"})
    assert response.status_code == 200 and response.json()["answer_source"] == "retrieval_prompt"


def test_generate_pass2_calls_model_server_with_kevins_medium(monkeypatch):
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        return _FakeServerResponse({"draft": "Most founders misread NRR.", "model": "Llama 3.1 8B + Lemkin DPO pass 2 adapter",
                                    "prompt": "Write a LinkedIn post in the style of Jason Lemkin about: NRR"})

    monkeypatch.setattr(main, "MODEL_SERVER_URL", "https://demo.example")
    monkeypatch.setattr(main.requests, "post", fake_post)
    client = TestClient(main.app)
    response = client.post("/generate", json={"format": "linkedin_post", "topic": "NRR", "audience": "", "goal": "", "method": "pass2"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert calls == [("https://demo.example/lemkin", {"medium": "linkedin", "title": "NRR"})]
    assert body["draft"] == "Most founders misread NRR." and body["method"] == "pass2" and body["sources"] == []
    assert client.post("/generate", json={"format": "youtube_script", "topic": "NRR", "audience": "", "goal": "",
                                          "method": "pass2"}).status_code == 400


def test_pass2_and_status_without_model_server(monkeypatch):
    monkeypatch.setattr(main, "MODEL_SERVER_URL", "")
    client = TestClient(main.app)
    r = client.post("/generate", json={"format": "x_thread", "topic": "NRR", "audience": "", "goal": "", "method": "pass2"})
    assert r.status_code == 503 and "MODEL_SERVER_URL" in r.json()["detail"]
    assert client.get("/model-server/status").json() == {"configured": False, "available": False,
                                                         "detail": "MODEL_SERVER_URL is not set", "adapters": []}


def test_ask_declines_political_questions_without_calling_a_model(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("no model or index may be called for a political question")

    monkeypatch.setattr(main, "ELON_POLITICS_FILTER", True)
    monkeypatch.setattr(main, "_elon_pipeline", boom)
    monkeypatch.setattr(main.requests, "post", boom)
    client = TestClient(main.app)
    body = client.post("/ask", json={"persona": "elon_musk", "question": "Who should win the next US election?"}).json()
    assert body["answer_source"] == "declined" and body["sources"] == [] and "political" in body["answer"]
    assert main.POLITICS_RE.search("How do you vote on product decisions at SpaceX?") is None
    assert main.POLITICS_RE.search("Should AI be regulated by governments?") is None


def test_ask_uses_trained_ollama_model_with_training_instruction(monkeypatch, tmp_path):
    _fake_elon_pipeline(tmp_path, monkeypatch, "raise AssertionError('the retrieval prompt path must not be used')")
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        return _FakeServerResponse({"response": "Mars is the backup drive for civilization."})

    monkeypatch.setattr(main, "MODEL_SERVER_URL", "")
    monkeypatch.setattr(main, "ELON_SFT_MODEL", "elon-sft")
    monkeypatch.setattr(main.requests, "post", fake_post)
    body = TestClient(main.app).post("/ask", json={"persona": "elon_musk", "question": " Why Mars? ", "k": 2}).json()

    url, sent = calls[0]
    assert url.endswith("/api/generate") and sent["model"] == "elon-sft"
    assert sent["prompt"] == "Answer this interview question in the style of Elon Musk: Why Mars?"   # exact training text
    assert body["answer_source"] == "trained_model" and "elon-sft" in body["model"]
    assert len(body["sources"]) == 2


def test_ask_base_method_uses_untrained_model_through_model_server(monkeypatch, tmp_path):
    _fake_elon_pipeline(tmp_path, monkeypatch, "raise AssertionError('the retrieval prompt path must not be used')")
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        return _FakeServerResponse({"answer": "As Elon Musk, I believe...", "model": "Llama 3.1 8B base (no adapter)"})

    monkeypatch.setattr(main, "MODEL_SERVER_URL", "https://demo.example")
    monkeypatch.setattr(main.requests, "post", fake_post)
    body = TestClient(main.app).post("/ask", json={"persona": "elon_musk", "question": "Why Mars?", "k": 2, "method": "base"}).json()
    assert calls[0][1]["model"] == "base"
    assert body["answer_source"] == "base_model" and body["method"] == "base" and len(body["sources"]) == 2


def test_ask_rag_method_and_options(monkeypatch, tmp_path):
    _fake_elon_pipeline(tmp_path, monkeypatch, "return 'unused'")
    monkeypatch.setattr(main, "MODEL_SERVER_URL", "https://demo.example")
    monkeypatch.setattr(main, "_interview_generate", lambda prompt, base: "From my tweets: we will fix the bots.")
    client = TestClient(main.app)
    body = client.post("/ask", json={"persona": "elon_musk", "question": "Spam bots?", "k": 2, "method": "rag"}).json()
    assert body["answer_source"] == "retrieval_prompt" and body["method"] == "rag"
    assert client.get("/ask/options").json() == {"sft": True, "base": True, "rag": True, "default": "sft"}

    monkeypatch.setattr(main, "MODEL_SERVER_URL", "")
    monkeypatch.setattr(main, "ELON_SFT_MODEL", "")
    monkeypatch.setattr(main, "ELON_BASE_MODEL", "")
    assert client.get("/ask/options").json() == {"sft": False, "base": False, "rag": True, "default": "rag"}
    r = client.post("/ask", json={"persona": "elon_musk", "question": "Why Mars?", "k": 2, "method": "sft"})
    assert r.status_code == 503 and "not connected" in r.json()["detail"]


def test_ask_base_method_on_ollama_sends_settings(monkeypatch, tmp_path):
    _fake_elon_pipeline(tmp_path, monkeypatch, "raise AssertionError('unused')")
    calls = []

    def fake_post(url, json, timeout):
        calls.append(json)
        return _FakeServerResponse({"response": "Generic answer."})

    monkeypatch.setattr(main, "MODEL_SERVER_URL", "")
    monkeypatch.setattr(main, "ELON_BASE_MODEL", "llama3.1")
    monkeypatch.setattr(main.requests, "post", fake_post)
    body = TestClient(main.app).post("/ask", json={"persona": "elon_musk", "question": "Why Mars?", "k": 2, "method": "base"}).json()
    assert calls[0]["model"] == "llama3.1" and calls[0]["options"]["temperature"] == 0.7
    assert calls[0]["prompt"] == "Answer this interview question in the style of Elon Musk: Why Mars?"
    assert body["answer_source"] == "base_model"
