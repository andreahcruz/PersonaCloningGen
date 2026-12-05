"""Demonstration backends.

Checkpoint 250 is the selected research model. Ollama remains a separate
legacy path. An Ollama tag, including lemkin-relabel, is never reported as
checkpoint 250.
"""
from __future__ import annotations

from pathlib import Path

from host_finetune.checkpoint250_pipeline import (
    EXPANDED_LIGHTRAG,
    EXPECTED_SHA256,
    FORMAT_KEYS,
    GenerationRequest,
    PipelineError,
    base_model_snapshot,
    generate,
    verify_checkpoint,
)

CHECKPOINT_BACKEND = "checkpoint250"
OLLAMA_BACKEND = "ollama"
BACKENDS = (CHECKPOINT_BACKEND, OLLAMA_BACKEND)
UI_CHECKPOINT = "Checkpoint 250 QLoRA"
UI_OLLAMA = "Ollama legacy"
UI_BACKENDS = (UI_CHECKPOINT, UI_OLLAMA)
APP_FORMATS = {
    "blog_draft": "blog",
    "linkedin_post": "linkedin",
    "x_thread": "x",
}


class DemoError(RuntimeError):
    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


def ui_backend_id(label: str) -> str:
    if label == UI_CHECKPOINT:
        return CHECKPOINT_BACKEND
    if label == UI_OLLAMA:
        return OLLAMA_BACKEND
    raise DemoError(f"Unknown generation backend: {label}")


def medium_for_app_format(format_name: str) -> str:
    medium = APP_FORMATS.get(format_name)
    if medium is None:
        raise DemoError(
            f"{format_name} is not a checkpoint-250 format.",
            hint="Checkpoint 250 demonstrates blog_draft, linkedin_post, and x_thread. youtube_script stays on the Ollama path.",
        )
    return medium


def preflight_checkpoint() -> dict:
    """Check the adapter files before a load. A missing snapshot is an error, not a fallback."""
    try:
        digest = verify_checkpoint()
        snapshot = base_model_snapshot()
        if not Path(snapshot).exists():
            raise PipelineError(
                f"The checkpoint-250 base-model snapshot is not on disk: {snapshot}. "
                "The Ollama models were not substituted."
            )
    except PipelineError as exc:
        raise DemoError(str(exc), hint="The Ollama models were not used in its place.") from exc
    return {
        "backend": CHECKPOINT_BACKEND,
        "is_checkpoint_250": True,
        "adapter_sha256": digest,
        "expected_sha256": EXPECTED_SHA256,
        "base_model_snapshot": snapshot,
        "retrieval": "off",
    }


def run_checkpoint(
    *,
    format_name: str,
    topic: str,
    budget: str = "october",
    persona: bool = False,
    format_spec: bool = False,
    dense: bool = False,
    lightrag: bool = False,
    seed: int = 42,
) -> dict:
    if dense and lightrag:
        raise DemoError("Choose dense retrieval or LightRAG. They are not combined.")
    medium = medium_for_app_format(format_name)
    retriever = None
    if dense:
        retriever = _dense_retriever()
    elif lightrag:
        retriever = _lightrag_retriever()
    request = GenerationRequest(
        topic=topic,
        medium=medium,
        budget=budget,
        persona=persona,
        format_spec=format_spec,
        dense=dense,
        lightrag=lightrag,
        seed=seed,
    )
    try:
        record = generate(request, retriever=retriever)
    except PipelineError as exc:
        raise DemoError(str(exc)) from exc
    record["app_format"] = format_name
    record["format_key"] = FORMAT_KEYS[medium]
    record["is_checkpoint_250"] = True
    record["ollama_model"] = None
    record["draft"] = record["answer"]
    return record


def run_ollama(**kwargs) -> dict:
    from generate import run_rag_pipeline

    draft = run_rag_pipeline(**kwargs)
    return {
        "draft": draft,
        "answer": draft,
        "backend": "ollama_legacy",
        "is_checkpoint_250": False,
        "ollama_model": kwargs.get("gen_model"),
        "app_format": kwargs.get("format_name"),
        "retrieval": "lemkin_content",
        "note": "Ollama GGUF path. This is not checkpoint 250, including when the tag is lemkin-relabel.",
    }


def run_selected(backend: str, **kwargs) -> dict:
    if backend in {CHECKPOINT_BACKEND, UI_CHECKPOINT}:
        allowed = {
            "format_name", "topic", "budget", "persona", "format_spec", "dense", "lightrag", "seed",
        }
        return run_checkpoint(**{key: value for key, value in kwargs.items() if key in allowed})
    if backend in {OLLAMA_BACKEND, UI_OLLAMA}:
        allowed = {
            "format_name", "topic", "audience", "goal", "cta", "k", "index_path",
            "persona_path", "format_specs_path", "ollama_base", "embed_model", "gen_model",
        }
        return run_ollama(**{key: value for key, value in kwargs.items() if key in allowed})
    raise DemoError(f"Unknown generation backend: {backend}")


def _dense_retriever():
    import chromadb
    from chromadb.config import Settings

    from host_finetune.rag_runtime import resolve_rag
    from host_finetune.rebuild_chroma import _embed_batch
    from host_finetune.train_only_index import query_excerpts

    selected = resolve_rag("v1")
    client = chromadb.PersistentClient(path=str(selected["path"]), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection(selected["collection"])
    if collection.count() < 1000:
        raise DemoError(f"{selected['collection']} has {collection.count()} documents and is not the train-only index.")

    def retriever(topic: str, medium: str) -> dict:
        del medium
        vector = _embed_batch([topic], "http://localhost:11434", "nomic-embed-text", cpu=True)[0]
        hits = query_excerpts(collection, vector, 3, where=None)
        return {"query": topic, "hits": hits, "backend": "dense", "collection": selected["collection"]}

    return retriever


def _lightrag_retriever():
    from host_finetune.lightrag_backend import query_documents_sync

    catalog = EXPANDED_LIGHTRAG / "catalog.jsonl"
    rows = sum(1 for line in catalog.read_text(encoding="utf-8").splitlines() if line.strip()) if catalog.is_file() else 0
    if rows < 1000:
        raise DemoError(
            f"LightRAG catalog at {catalog} has {rows} rows. The 3-document default store is not a full corpus.",
            hint="Use artifacts/lightrag/model_f/storage_expand_v1 after its provenance check.",
        )

    def retriever(topic: str, medium: str) -> dict:
        del medium
        payload = query_documents_sync(
            topic,
            EXPANDED_LIGHTRAG,
            "hybrid",
            base_url="http://localhost:11434",
            evidence_budget=2,
            max_per_source=1,
        )
        payload["backend"] = "lightrag"
        payload["workdir"] = str(EXPANDED_LIGHTRAG)
        payload["catalog_rows"] = rows
        payload["partial_index"] = True
        return payload

    return retriever
