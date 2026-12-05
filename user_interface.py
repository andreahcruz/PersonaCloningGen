#!/usr/bin/env python3
"""
Streamlit UI for Lemkin-style B2B content generation.
Run: streamlit run user_interface.py
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import requests
import streamlit as st

from generate import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_GEN_MODEL,
    OLLAMA_BASE_DEFAULT,
    LemkinError,
    check_dependencies,
    configure_logging,
)
from host_finetune.demo_backend import (
    UI_BACKENDS,
    UI_CHECKPOINT,
    DemoError,
    preflight_checkpoint,
    run_selected,
    ui_backend_id,
)
from host_finetune.production_writer import ProductionContractError, run_production_generation
from host_finetune.related_sources import DISCLAIMER, retrieve_related_sources

configure_logging()
logger = logging.getLogger("lemkin.ui")

BASE = Path(__file__).parent

# Shown first when those tags exist in Ollama (see ``register_ollama.py`` / ``ollama create``).
_FT_MODEL_ORDER = (
    "llama3.1",
    "lemkin-cleaned",
    "lemkin-balanced",
    "lemkin-r32",
    "lemkin-clone",
    "lemkin-smoke20",
    "lemkin-lora-v3",
)


def _ollama_model_tags(base_url: str) -> list[str]:
    """Names returned by Ollama (e.g. ``lemkin-clone:latest``). Empty if unreachable."""
    url = (base_url or "").strip().rstrip("/")
    if not url:
        return []
    try:
        r = requests.get(f"{url}/api/tags", timeout=5)
        r.raise_for_status()
        out: list[str] = []
        for m in r.json().get("models") or []:
            n = (m.get("name") or "").strip()
            if n:
                out.append(n)
        return sorted(set(out))
    except Exception as e:  # noqa: BLE001 - the UI falls back to common names
        logger.warning("could not list Ollama models at %s: %s", url, e)
        return []


def _gen_model_options(ollama_base: str) -> tuple[list[str], bool]:
    """Build selectbox options + whether Ollama listing succeeded."""
    tags = _ollama_model_tags(ollama_base)
    if not tags:
        # Offline / wrong URL: still offer common names + Other
        return list(_FT_MODEL_ORDER) + ["Other..."], False

    def base_name(tag: str) -> str:
        return tag.split(":", 1)[0]

    seen: set[str] = set()
    ordered: list[str] = []

    def add(tag: str) -> None:
        if tag not in seen:
            ordered.append(tag)
            seen.add(tag)

    hint_bases = {base_name(t): t for t in tags}
    for hint in _FT_MODEL_ORDER:
        if hint in hint_bases:
            add(hint_bases[hint])
    for t in tags:
        add(t)
    add("Other...")
    return ordered, True


def run_generation(**kwargs) -> dict:
    return run_selected(**kwargs)


use_chroma_http = os.environ.get("CHROMA_USE_HTTP", "").lower() in ("1", "true", "yes")
default_ollama = os.environ.get("OLLAMA_BASE", OLLAMA_BASE_DEFAULT)

MEDIUM_LABELS = {"blog": "Blog", "linkedin": "LinkedIn", "x": "X / Twitter"}

st.set_page_config(page_title="Lemkin-style Generator", layout="wide")
st.title("Jason Lemkin–style content generator")
st.caption(
    "Production writer: Joint735. The draft is generated from the medium line and your request. "
    "Related sources, when shown, are a separate lookup and are not written into the prompt."
)

if "joint735_result" not in st.session_state:
    st.session_state.joint735_result = None
if "inspected_sources" not in st.session_state:
    st.session_state.inspected_sources = None

medium = st.selectbox("Medium", ["blog", "linkedin", "x"], format_func=lambda key: MEDIUM_LABELS[key])
request = st.text_area(
    "Request",
    placeholder="Write a blog post in the style of Jason Lemkin about: hiring a VP of Sales",
    height=120,
)
show_sources = st.checkbox("Show related sources", value=False, help=DISCLAIMER)
generate_btn = st.button("Generate", type="primary")
inspect_btn = st.button("Inspect related sources")

with st.sidebar:
    with st.expander("Research comparison"):
        st.caption("Historical backends. These are not the production writer.")
        backend_label = st.selectbox(
            "Generation backend",
            list(UI_BACKENDS),
            index=0,
            help="Checkpoint 250 loads the QLoRA adapter. Ollama legacy does not.",
        )
        format_name = st.selectbox(
            "Format",
            ["blog_draft", "linkedin_post", "x_thread", "youtube_script"],
        )
        topic = st.text_input("Topic", placeholder="e.g. Hiring a VP Sales in 2026")
        audience = st.text_input("Audience", placeholder="e.g. B2B founders at $5–20M ARR")
        goal = st.text_input("Goal", placeholder="e.g. share one sharp takeaway")
        cta = st.text_input("Call to action", value="none")
        k = st.slider("Chunks to retrieve", min_value=4, max_value=20, value=8)
        with st.expander("Advanced"):
            index_path = st.text_input("Local Chroma path (ignored when CHROMA_USE_HTTP is set)", value="data/index")
            ollama_base = st.text_input("Ollama base URL", value=default_ollama)
            embed_model = st.text_input("Embed model", value=DEFAULT_EMBED_MODEL)
            gen_opts, ollama_ok = _gen_model_options(ollama_base)
            if ollama_ok:
                st.caption(f"Models from Ollama at `{ollama_base}` ({len(gen_opts) - 1} tags).")
            else:
                st.caption("Could not list models from Ollama — showing common names.")
            gen_model_choice = st.selectbox("Generate model", gen_opts, index=0)
            if gen_model_choice == "Other...":
                gen_model = st.text_input("Custom Ollama model", value=DEFAULT_GEN_MODEL)
            else:
                gen_model = gen_model_choice
        checkpoint_budget = "october"
        use_persona = False
        use_format_spec = False
        if backend_label == UI_CHECKPOINT:
            checkpoint_budget = st.selectbox(
                "Token budget",
                ["october", "production"],
                index=0,
                format_func=lambda name: "October evaluation (blog 768)" if name == "october" else "Production length (blog 2,008)",
            )
            use_persona = st.checkbox("Add structured persona profile", value=False)
            use_format_spec = st.checkbox("Add format specification", value=False)
            st.caption("Checkpoint 250 retrieval stays off unless a later research control enables it.")
        historical_btn = st.button("Generate historical comparison", use_container_width=True)
    with st.expander("System check"):
        st.caption("Checks Ollama, the selected models, Chroma and the local files.")
        run_check = st.button("Run system check", use_container_width=True)

index_path_resolved = BASE / index_path
persona_path = BASE / "data" / "persona_profile.json"
format_specs_path = BASE / "formats" / "format_specs.yaml"

if run_check:
    with st.spinner("Checking dependencies..."):
        check_rows = check_dependencies(
            ollama_base, embed_model, gen_model,
            persona_path, format_specs_path, index_path_resolved,
        )
        if backend_label == UI_CHECKPOINT:
            try:
                ready = preflight_checkpoint()
                check_rows = [("checkpoint 250", True, ready["adapter_sha256"])] + list(check_rows)
            except DemoError as exc:
                check_rows = [("checkpoint 250", False, str(exc))] + list(check_rows)
    for check_name, check_ok, check_detail in check_rows:
        (st.success if check_ok else st.error)(f"{check_name}: {check_detail}")

def _render_validation(report: dict) -> None:
    st.subheader("Output validation")
    st.caption(report["notes"][0])
    limit = "no platform character cap" if report["platform_limit"] is None else str(report["platform_limit"])
    length = "within the platform limit" if report["platform_compliant"] else "over the platform limit"
    st.markdown(
        f"Words: {report['words']}. Characters: {report['characters']}. "
        f"Platform length ({limit}): {length}."
    )
    if report["incomplete_ending"]:
        st.warning(f"Potential incomplete ending ({report['completion_reason']}). This is a heuristic warning.")
    if report["repetition_warning"]:
        st.warning("Repetition warning. This is a heuristic warning.")
    missing = ", ".join(item["value"] for item in report["potential_missing_supplied_quantities"] if item.get("value"))
    unsupported = ", ".join(item["value"] for item in report["potential_unsupported_quantities"] if item.get("value"))
    if missing:
        st.warning(f"Potential missing supplied quantities: {missing}. Heuristic warning, not a verified factual assessment.")
    if unsupported:
        st.warning(f"Potential unsupported numerical claims: {unsupported}. Heuristic warning, not a verified factual assessment.")


def _render_sources(sources: dict) -> None:
    st.subheader("Related sources")
    st.info(sources["disclaimer"])
    st.caption("Showing these passages does not claim that the draft is grounded.")
    if not sources.get("available"):
        st.warning(sources.get("message") or "No relevant source is available for this request.")
        return
    for passage in sources["passages"]:
        st.markdown(f"**{passage['title'] or 'Title unavailable'}**")
        st.caption(
            f"Source {passage['source_id']}. "
            f"Link: {passage['link'] or 'unavailable'}. "
            f"Date: {passage['date'] or 'unavailable'}. "
            "Related passage, not a citation for the draft."
        )
        st.text(passage["excerpt"])


def _lookup_sources(query: str) -> dict:
    try:
        return retrieve_related_sources(query)
    except Exception as exc:  # noqa: BLE001 - display the lookup failure without changing a draft
        logger.exception("related-source lookup failed")
        return {
            "available": False,
            "message": f"Related-source lookup failed: {exc}",
            "disclaimer": DISCLAIMER,
            "passages": [],
            "injected_into_prompt": False,
        }


if inspect_btn:
    if not request.strip():
        st.error("Please enter a request.")
    else:
        st.session_state.inspected_sources = _lookup_sources(request.strip())

if generate_btn:
    if not request.strip():
        st.error("Please enter a request.")
    else:
        with st.spinner("Generating with Joint735..."):
            try:
                st.session_state.joint735_result = run_production_generation(medium, request.strip(), seed=42)
                st.session_state.inspected_sources = None
            except ProductionContractError as exc:
                logger.exception("production generation failed")
                st.error(f"Generation failed: {exc}")
            except Exception as exc:  # noqa: BLE001
                logger.exception("unexpected error in production generate handler")
                st.error(f"Unexpected error: {exc}")
                st.info("See the app log for the traceback: `docker compose logs streamlit`.")

production = st.session_state.joint735_result
if production:
    st.success("Done!")
    st.subheader("Generated draft")
    st.caption(
        "Writer: Joint735. Dense RAG, LightRAG, style exemplars, persona profiles, "
        "detailed format guidance, and PersonaRAG are off."
    )
    st.text_area("Generated draft", value=production["draft"], height=280)
    _render_validation(production["validation"])
    st.download_button(
        label="Download as .md",
        data=production["draft"],
        file_name=f"lemkin_{production['medium']}.md",
        mime="text/markdown",
    )

if show_sources:
    source_query = production["request"] if production else request.strip()
    if source_query:
        _render_sources(_lookup_sources(source_query))
elif st.session_state.inspected_sources:
    _render_sources(st.session_state.inspected_sources)

if historical_btn:
    backend_id = ui_backend_id(backend_label)
    missing_topic = not topic.strip()
    ollama_brief_missing = backend_id == "ollama" and (not audience.strip() or not goal.strip())
    if missing_topic:
        st.error("Please enter a topic.")
    elif ollama_brief_missing and not audience.strip():
        st.error("Please enter an audience.")
    elif ollama_brief_missing and not goal.strip():
        st.error("Please enter a goal.")
    elif backend_id == "ollama" and not format_specs_path.exists():
        st.error(f"Format specs not found: {format_specs_path}")
    elif backend_id == "ollama" and not persona_path.exists():
        st.error(
            f"Persona profile not found: {persona_path}. "
            "Run the Airflow DAG through extract_persona (or copy persona_profile.json into ./data)."
        )
    elif backend_id == "ollama" and not use_chroma_http and not index_path_resolved.exists():
        st.error(
            f"Index not found at {index_path_resolved}. "
            "Set CHROMA_USE_HTTP=true for Docker, or build a local Chroma index."
        )
    else:
        spinner = "Loading checkpoint 250 and generating..." if backend_id == "checkpoint250" else "Embedding query, retrieving chunks, generating..."
        with st.spinner(spinner):
            try:
                result = run_generation(
                    backend=backend_label,
                    format_name=format_name,
                    topic=topic.strip(),
                    audience=audience.strip(),
                    goal=goal.strip(),
                    cta=cta.strip() or "none",
                    k=k,
                    index_path=index_path_resolved,
                    persona_path=persona_path,
                    format_specs_path=format_specs_path,
                    ollama_base=ollama_base,
                    embed_model=embed_model,
                    gen_model=gen_model,
                    budget=checkpoint_budget,
                    persona=use_persona,
                    format_spec=use_format_spec,
                    seed=42,
                )
                draft = result["draft"]
                st.success("Done!")
                st.subheader("Output")
                st.markdown(draft)
                label = "checkpoint 250" if result.get("is_checkpoint_250") else f"Ollama legacy ({result.get('ollama_model')})"
                st.caption(
                    f"Historical comparison. Backend: {label}. This is not the production writer. "
                    "This label is taken from the backend result, not from the menu alone."
                )
                st.json({
                    key: result.get(key)
                    for key in (
                        "backend", "is_checkpoint_250", "ollama_model", "adapter_sha256",
                        "base_model_snapshot", "budget", "max_new_tokens", "prompt_tokens",
                        "stop_reason", "validation_status", "retrieval", "seed", "instruction",
                    )
                    if key in result
                })
                st.download_button(
                    label="Download as .md",
                    data=draft,
                    file_name=f"lemkin_{format_name}_{topic[:30].replace(' ', '_')}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            except (LemkinError, DemoError) as e:
                logger.exception("generation failed")
                st.error(f"Generation failed: {e}")
                if getattr(e, "hint", ""):
                    st.info(e.hint)
            except Exception as e:  # noqa: BLE001 - last resort; full traceback is in the logs
                logger.exception("unexpected error in Streamlit generate handler")
                st.error(f"Unexpected error: {e}")
                st.info("See the app log for the traceback: `docker compose logs streamlit`.")
