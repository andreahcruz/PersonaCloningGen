#!/usr/bin/env python3
"""FastAPI backend wrapping the RAG generation pipeline (generate.py) for the web frontend.

Run: uvicorn main:app --reload --port 8000
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from generate import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_GEN_MODEL,
    OLLAMA_BASE_DEFAULT,
    load_format_spec,
)
from host_finetune.demo_backend import CHECKPOINT_BACKEND, DemoError, run_selected
from host_finetune.production_writer import ProductionContractError, run_production_generation
from host_finetune.related_sources import retrieve_related_sources

BASE = Path(__file__).resolve().parent.parent
FORMAT_SPECS_PATH = BASE / "formats" / "format_specs.yaml"
PERSONA_PATH = BASE / "data" / "persona_profile.json"
INDEX_PATH = BASE / "data" / "index"

app = FastAPI(title="Lemkin Content Generator API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    format: str = "blog"
    topic: str = ""
    request: str = ""
    audience: str = ""
    goal: str = ""
    cta: str = "none"
    k: int = Field(default=8, ge=1, le=20)
    backend: str = "joint735"
    budget: str = "october"
    seed: int = 42
    show_related_sources: bool = False


class GenerateResponse(BaseModel):
    draft: str
    backend: str
    is_checkpoint_250: bool
    is_production_writer: bool = False
    ollama_model: str | None = None
    adapter_sha256: str | None = None
    stop_reason: str | None = None
    max_new_tokens: int | None = None
    validation_status: list[str] = Field(default_factory=list)
    validation: dict = Field(default_factory=dict)
    related_sources: dict | None = None
    seed: int | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/formats")
def list_formats() -> list[str]:
    if not FORMAT_SPECS_PATH.exists():
        raise HTTPException(500, f"Format specs not found: {FORMAT_SPECS_PATH}")
    with open(FORMAT_SPECS_PATH, encoding="utf-8") as f:
        return list(yaml.safe_load(f).keys())


def _production_medium(format_name: str) -> str:
    return {"blog": "blog", "blog_draft": "blog", "linkedin": "linkedin", "linkedin_post": "linkedin", "x": "x", "x_thread": "x"}.get(
        (format_name or "").strip().casefold(),
        "",
    )


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    if req.backend == "joint735":
        medium = _production_medium(req.format)
        if not medium:
            raise HTTPException(400, "format must be blog, linkedin, or x")
        user_request = (req.request or req.topic).strip()
        if not user_request:
            raise HTTPException(400, "request is empty")
        try:
            result = run_production_generation(medium, user_request, seed=req.seed)
        except ProductionContractError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, f"Generation failed: {exc}") from exc
        sources = None
        if req.show_related_sources:
            try:
                sources = retrieve_related_sources(result["request"])
            except Exception as exc:
                sources = {
                    "available": False,
                    "injected_into_prompt": False,
                    "message": f"Related-source lookup failed: {exc}",
                    "passages": [],
                }
        return GenerateResponse(
            draft=result["draft"],
            backend="joint735",
            is_checkpoint_250=False,
            is_production_writer=True,
            adapter_sha256=result.get("adapter_directory_hash"),
            stop_reason=result.get("stop_reason"),
            max_new_tokens=result.get("max_new_tokens"),
            validation=result.get("validation") or {},
            related_sources=sources,
            seed=result.get("seed"),
        )
    if req.backend not in {"checkpoint250", "ollama"}:
        raise HTTPException(400, "backend must be joint735, checkpoint250, or ollama")
    if req.backend == "ollama":
        if not PERSONA_PATH.exists():
            raise HTTPException(500, f"Persona profile not found: {PERSONA_PATH}")
        try:
            load_format_spec(FORMAT_SPECS_PATH, req.format)
        except (KeyError, FileNotFoundError, Exception) as e:
            raise HTTPException(400, str(e)) from e
        if not req.audience.strip() or not req.goal.strip():
            raise HTTPException(400, "The Ollama backend requires audience and goal.")
    try:
        result = run_selected(
            req.backend,
            format_name=req.format,
            topic=req.topic,
            audience=req.audience,
            goal=req.goal,
            cta=req.cta,
            k=req.k,
            index_path=INDEX_PATH,
            persona_path=PERSONA_PATH,
            format_specs_path=FORMAT_SPECS_PATH,
            ollama_base=os.environ.get("OLLAMA_BASE", OLLAMA_BASE_DEFAULT),
            embed_model=os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL),
            gen_model=os.environ.get("GEN_MODEL", DEFAULT_GEN_MODEL),
            budget=req.budget,
            seed=req.seed,
        )
    except DemoError as exc:
        raise HTTPException(502, f"Generation failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(502, f"Generation failed: {exc}") from exc
    return GenerateResponse(
        draft=result["draft"],
        backend=CHECKPOINT_BACKEND if result.get("is_checkpoint_250") else "ollama",
        is_checkpoint_250=bool(result.get("is_checkpoint_250")),
        ollama_model=result.get("ollama_model"),
        adapter_sha256=result.get("adapter_sha256"),
        stop_reason=result.get("stop_reason"),
        max_new_tokens=result.get("max_new_tokens"),
        validation_status=list(result.get("validation_status") or []),
    )
