from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("starlette")
from fastapi.testclient import TestClient

from backend import main


def test_step735_is_a_selectable_cpu_method_when_private_server_responds(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "Hire when the process works. Then teach it."}, "finish_reason": "stop"}]}

    calls = []
    monkeypatch.setattr(main, "DPO_STEP735_BASE", "http://private-adapter:8080")
    monkeypatch.setattr(main.requests, "post", lambda url, **kwargs: calls.append((url, kwargs)) or Response())
    response = TestClient(main.app).post("/generate", json={"method": "dpo_step735", "format": "linkedin_post", "topic": "first sales hire"})
    assert response.status_code == 200
    assert response.json()["method"] == "dpo_step735"
    assert response.json()["draft"] == "Hire when the process works. Then teach it."
    assert calls[0][0] == "http://private-adapter:8080/v1/chat/completions"
    assert calls[0][1]["json"]["seed"] == 42
    assert calls[0][1]["json"]["lora"] == [{"id": 0, "scale": 1.0}]
    assert calls[0][1]["json"]["cache_prompt"] is False
    assert calls[0][1]["json"]["messages"][0]["content"] == (
        "Write a LinkedIn post in the style of Jason Lemkin about: first sales hire"
    )


def test_step735_rejects_unsupported_format_without_server_call(monkeypatch):
    monkeypatch.setattr(main.requests, "post", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("server called")))
    response = TestClient(main.app).post("/generate", json={"method": "dpo_step735", "format": "blog_draft", "topic": "retention"})
    assert response.status_code == 400


def test_step735_is_unavailable_without_private_server(monkeypatch):
    monkeypatch.setattr(main, "DPO_STEP735_BASE", "")
    assert TestClient(main.app).get("/dpo-step735/status").json()["available"] is False
    response = TestClient(main.app).post("/generate", json={"method": "dpo_step735", "format": "x_thread", "topic": "retention"})
    assert response.status_code == 503


def test_elon_interview_uses_its_own_index_and_reports_related_sources(monkeypatch):
    monkeypatch.setattr(main, "_interview_generate", lambda prompt, _base: "Rocket design starts with physics.")
    response = TestClient(main.app).post("/ask", json={"persona": "elon_musk", "question": "How do rockets land?", "method": "rag", "style": "interview", "k": 2})
    assert response.status_code == 200
    assert response.json()["method"] == "rag"
    assert response.json()["answer"] == "Rocket design starts with physics."
    assert response.json()["sources"]
    assert all("text" in item for item in response.json()["sources"])


def test_elon_politics_filter_never_calls_a_model(monkeypatch):
    monkeypatch.setattr(main, "_elon_pipeline", lambda: (_ for _ in ()).throw(AssertionError("pipeline called")))
    response = TestClient(main.app).post("/ask", json={"persona": "elon_musk", "question": "Who should I vote for?"})
    assert response.status_code == 200
    assert response.json()["answer_source"] == "declined"
    assert response.json()["sources"] == []


def test_elon_sft_uses_separate_lora_on_shared_cpu_server(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "We iterate from first principles."}, "finish_reason": "stop"}]}

    calls = []
    monkeypatch.setattr(main, "MODEL_SERVER_URL", "")
    monkeypatch.setattr(main, "ELON_SFT_BASE", "http://private-adapter:8080")
    monkeypatch.setattr(main.requests, "post", lambda url, **kwargs: calls.append((url, kwargs)) or Response())
    answer, label = main._elon_direct_answer("sft", "How do you improve rockets?", "http://ollama:11434")
    assert answer == "We iterate from first principles."
    assert "Elon SFT" in label
    assert calls[0][0] == "http://private-adapter:8080/v1/chat/completions"
    assert calls[0][1]["json"]["lora"] == [{"id": 1, "scale": 1.0}]
    assert calls[0][1]["json"]["cache_prompt"] is False


def test_ontology_source_authorship_caveat_reaches_api_card():
    rows = main._source_payload([{
        "text": "Exact source quote", "claim": "A source-supported assertion",
        "source_author_status": "dataset_attributed_unverified",
        "validation_origin": "automated",
    }])
    assert rows[0]["source_author_status"] == "dataset_attributed_unverified"


def test_numeric_rank_is_not_a_hashtag_but_a_word_tag_is():
    draft = "The #1 priority is a real customer conversation. Keep it specific. Then follow up."
    assert main._format_check("x_thread", "ontology_rag", draft).status == "pass"
    assert main._format_check("x_thread", "ontology_rag", draft + " #Growth").status == "fail"


def test_ontology_refuses_zero_claims_without_writer_call(monkeypatch):
    assert main.required_ontology_claims("blog_draft") == 1
    assert main.required_ontology_claims("x_thread") == 1
    fake = SimpleNamespace(
        status=lambda: SimpleNamespace(available=True),
        retrieve=lambda _embedding, **_kwargs: {"status": "insufficient_evidence", "claims": [],
                                     "sources": [], "exclusions": []},
    )
    monkeypatch.setattr(main, "ontology_retriever", fake)
    monkeypatch.setattr(main, "_settings", lambda: ("http://unused", main.ONTOLOGY_EMBED_MODEL, "llama3.1:8b", "lemkin-qlora"))
    monkeypatch.setattr(main, "ollama_embed", lambda *_args: [0.0] * 768)
    monkeypatch.setattr(main, "write_audit", lambda *_args: None)
    monkeypatch.setattr(main, "ontology_chat", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("writer called")))
    response = TestClient(main.app).post("/generate", json={"method": "ontology_rag", "format": "blog_draft", "topic": "Raising prices"})
    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_evidence"
    assert response.json()["draft"] is None
    assert response.json()["evidence_pack"]["selected_claims"] == 0


def test_ontology_one_claim_uses_short_blog_prompt_without_changing_direct_qlora():
    assert "up to 100 words" in main.ontology_writer_format_prompt("blog_draft", "a supported claim", 1)
    assert "250 words" in main.direct_qlora_prompt("blog_draft", "a supported claim")
    assert main._format_check("blog_draft", "ontology_rag", "One narrow supported point.").status == "pass"
    assert "1–3 complete sentences" in main.ontology_writer_format_prompt("x_thread", "a supported claim", 2)
    assert main._format_check("x_thread", "ontology_rag", "One supported point.").status == "pass"
    assert main._format_check("x_thread", "qlora", "One supported point.").status == "fail"


def test_ontology_writer_translates_evidence_into_first_person():
    prompt = main.ontology_prompt(
        main.ontology_writer_format_prompt("x_thread", "winning back churned customers", 1),
        "winning back churned customers",
        [{"claim": "Jason Lemkin recommends inviting churned customers to webinars."}],
    )
    assert "speaking in the first person" in prompt
    assert "never describe Jason Lemkin in the third person" in prompt
    assert "claims above are evidence notes, not sentences to copy" in prompt
    assert "Prefer the exact wording" not in prompt


def test_ontology_one_claim_calls_writer_but_withholds_failed_screen(monkeypatch):
    fake = SimpleNamespace(
        status=lambda: SimpleNamespace(available=True),
        retrieve=lambda _embedding, **_kwargs: {
            "status": "complete",
            "claims": [{"assertion_id": "a1", "claim": "Jason Lemkin discourages raising prices as a growth strategy."}],
            "sources": [{"text": "Do not raise prices just to create growth."}],
            "exclusions": [],
        },
    )
    audits = []
    writer_calls = []
    monkeypatch.setattr(main, "ontology_retriever", fake)
    monkeypatch.setattr(main, "_settings", lambda: ("http://unused", main.ONTOLOGY_EMBED_MODEL, "llama3.1:8b", "lemkin-qlora"))
    monkeypatch.setattr(main, "ollama_embed", lambda *_args: [0.0] * 768)
    monkeypatch.setattr(main, "write_audit", lambda _directory, payload: audits.append(payload))
    monkeypatch.setattr(main, "ontology_chat", lambda prompt, *_args, **_kwargs: (
        writer_calls.append(prompt) or {"draft": "Raising prices always backfires.", "finish_reason": "stop"}
    ))
    screen_calls = []
    monkeypatch.setattr(main, "screen_draft", lambda *_args, **kwargs: (
        screen_calls.append(kwargs) or {
            "verdict": "unsupported", "reason": "unsupported_expansion", "unsupported_assertions": ["always backfires"]
        }
    ))

    response = TestClient(main.app).post("/generate", json={
        "method": "ontology_rag", "format": "blog_draft", "topic": "Raising prices"
    })

    assert response.status_code == 200
    assert response.json()["status"] == "draft_withheld"
    assert response.json()["draft"] is None
    assert len(writer_calls) == 1
    assert "about Raising prices." in writer_calls[0]
    assert "about Jason Lemkin discourages" not in writer_calls[0]
    assert audits[0]["draft"] == "Raising prices always backfires."
    assert audits[0]["status"] == "draft_withheld"
    assert screen_calls[0]["require_author_voice"] is True


def test_ontology_first_person_draft_reaches_api_with_evidence(monkeypatch):
    claims = [
        {"assertion_id": "a1", "claim": "Jason Lemkin recommends inviting churned customers to new product releases and webinars.",
         "support_quote": "Invite churned customers to new product releases and webinars to win them back."},
        {"assertion_id": "a2", "claim": "Jason Lemkin discourages letting SDRs or AEs turn reactivation efforts into spam.",
         "support_quote": "Do not let SDRs or AEs turn win-back efforts into spam."},
    ]
    fake = SimpleNamespace(
        status=lambda: SimpleNamespace(available=True),
        retrieve=lambda _embedding, **_kwargs: {
            "status": "complete", "claims": claims,
            "sources": [{"text": claim["support_quote"], "claim": claim["claim"]} for claim in claims],
            "exclusions": [],
        },
    )
    draft = ("I recommend inviting churned customers to new product releases and webinars. "
             "I discourage letting SDRs or AEs turn reactivation efforts into spam.")
    monkeypatch.setattr(main, "ontology_retriever", fake)
    monkeypatch.setattr(main, "_settings", lambda: ("http://unused", main.ONTOLOGY_EMBED_MODEL, "llama3.1:8b", "lemkin-qlora"))
    monkeypatch.setattr(main, "ollama_embed", lambda *_args: [0.0] * 768)
    monkeypatch.setattr(main, "write_audit", lambda *_args: None)
    monkeypatch.setattr(main, "ontology_chat", lambda *_args, **_kwargs: {
        "draft": draft, "finish_reason": "stop",
    })

    response = TestClient(main.app).post("/generate", json={
        "method": "ontology_rag", "format": "x_thread",
        "topic": "How should we win back customers who left?",
    })

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "complete"
    assert body["draft"] == draft
    assert len(body["evidence_pack"]["claims"]) == 2


def test_ontology_x_check_rejects_question_echo_even_with_three_sentences():
    req = main.GenerateRequest(method="ontology_rag", format="x_thread",
                               topic="Should I let my VP of Sales pick the CRM?")
    draft = "Should I let my VP of Sales pick the CRM?\nYes.\nLet them pick it."
    checks = main._draft_checks(draft, [], req, main.direct_qlora_prompt("x_thread", req.topic))
    assert checks.format_compliance.status == "fail"
    assert "repeating the question" in checks.format_compliance.detail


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
