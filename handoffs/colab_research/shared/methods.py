"""Status checks for the ten assigned methods.

A smoke run records what is implemented and what is blocked. It does not
invent paper prompts, train an adapter, or score the frozen test.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from shared.artifacts import ADAPTER_SHA256, BASE_MODEL_ID, BASE_REVISION
from shared.persistence import append_jsonl, output_dir
from shared.repo import repo_root
from shared.reporting import new_record, write_record

PAPERS = {
    "M-APR": {
        "citation": "Wang, Zhang, Agrawal, Gao, Song, and Chen. CharacterBot / Beyond Profile. Local library [005]. APR is the third-person paraphrase transform in that paper, not a separate model.",
        "path": "docs/research/papers/[005] Li 2025 - Beyond Profile Deep Persona Simulation.pdf",
        "fidelity": "prompt_transcribed_dataset_not_built",
    },
    "M-ZEROSTYLUS": {
        "citation": "Wu and Deng, ZeroStylus. Local library [046]. Sentence and paragraph templates, no fine-tuning.",
        "path": "docs/research/papers/[046] Wu 2025 - Long Text Style Transfer Dual-Layered.pdf",
        "fidelity": "paper_local_templates_not_extracted",
    },
    "M-PERSONARAG": {
        "citation": "Zerhoudi and Granitzer, PersonaRAG. Local library [044]. User-centric agents over interaction history.",
        "path": "docs/research/papers/[044] Zerhoudi 2024 - PersonaRAG.pdf",
        "fidelity": "not_implemented",
    },
    "M-RAGS-STYLE": {
        "citation": "RAGs to Style, anthology 2024.personalize-1.11. Ranks documents by cosine similarity to a mean Wegmann style embedding and also fine-tunes Flan-T5.",
        "path": "research_campaign/papers/rags-to-style-2024.personalize-1.11.pdf",
        "fidelity": "adapted_ranking_pilot_not_flan_t5",
    },
    "M-LIGHTRAG": {
        "citation": "Guo et al., LightRAG. Local library [113]. Dual-level graph retrieval.",
        "path": "docs/research/papers/[113] Guo 2025 - LightRAG Simple and Fast Retrieval-Augmented Generation.pdf",
        "fidelity": "historical_f_rel_on_october_adapter",
    },
    "M-ONTOLOGY": {
        "citation": "No ontology-RAG method paper is registered. Project contract: docs/architecture/ONTOLOGY_PLAN.md and ONT-01.",
        "path": "docs/architecture/ONTOLOGY_PLAN.md",
        "fidelity": "contracts_only",
    },
    "M-CHEN-PROMPT": {
        "citation": "Chen and Moscholios, arXiv:2410.03848v1. Local library [059].",
        "path": "docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf",
        "fidelity": "blocked_missing_prompt_strings",
    },
    "M-ELICIT": {
        "citation": "Style-eliciting prompts. Local file research_campaign/papers/eliciting-2606.05716.pdf. A decoder maps a style vector to a natural-language prompt.",
        "path": "research_campaign/papers/eliciting-2606.05716.pdf",
        "fidelity": "paper_local_decoder_missing",
    },
    "M-LOGIC": {
        "citation": "No local LOGIC paper. An arXiv query for LOGIC did not identify this method.",
        "path": None,
        "fidelity": "blocked_paper_missing",
    },
    "M-PERFINE": {
        "citation": "No local PerFine paper. arXiv:2510.24469 was returned by search and was not accepted as this method.",
        "path": None,
        "fidelity": "blocked_paper_missing",
    },
}


def _exists(relative: str | None) -> bool:
    if not relative:
        return False
    return (repo_root() / relative).exists()


def smoke(method_id: str) -> dict:
    if method_id not in PAPERS:
        raise KeyError(f"Unknown method {method_id}")
    paper = PAPERS[method_id]
    record = new_record(method_id, f"COLAB-{method_id}-SMOKE")
    record["paper"] = paper["citation"]
    record["implementation_fidelity"] = paper["fidelity"]
    record["model_name"] = BASE_MODEL_ID
    record["model_revision"] = BASE_REVISION
    record["adapter_sha256"] = ADAPTER_SHA256
    record["dataset_version"] = "see ARTIFACT_MANIFEST.json"
    record["seed"] = None
    record["configuration"] = {"mode": "smoke", "frozen_test_opened": False}
    record["limitations"] = [
        "Smoke mode does not generate with checkpoint 250 and does not score the 32-topic test.",
        "Checkpoint 250 is the performance benchmark. It is not the required initialization for a method whose paper starts from the base model.",
    ]
    blockers = _blockers(method_id)
    record["errors"] = blockers
    record["status"] = "blocked" if blockers else "smoke_checked"
    if method_id == "M-APR":
        record["configuration"]["rendered_prompt_chars"] = len(_apr_prompt())
        record["status"] = "prepared"
        record["limitations"].append(
            "APR is a paraphrase transform. Rendering the English-adapted prompt is not a trained APR model and not a perspective label."
        )
    destination = output_dir(method_id)
    write_record(record, destination)
    append_jsonl(destination / "events.jsonl", {"event": "smoke", "status": record["status"]})
    return record


def _blockers(method_id: str) -> list[str]:
    paper = PAPERS[method_id]
    blockers: list[str] = []
    if paper["path"] and not _exists(paper["path"]):
        blockers.append(f"Missing local source: {paper['path']}")
    if method_id == "M-ZEROSTYLUS":
        blockers.append(
            "Template procedure has not been extracted into configs/zerostylus_templates.json. Do not invent templates and call them ZeroStylus."
        )
    elif method_id == "M-PERSONARAG":
        blockers.append(
            "persona_pipeline/jobs/persona_rag.py is a vocabulary rerank. It is not PersonaRAG. The agent loop is not implemented."
        )
    elif method_id == "M-RAGS-STYLE":
        blockers.append(
            "EXP-20261122-001 is a checkpoint-250 ranking pilot. It did not fine-tune Flan-T5. Do not report it as the paper's full experiment."
        )
    elif method_id == "M-LIGHTRAG":
        blockers.append(
            "Official F-REL used the October relabel adapter and a partial graph. It has not been crossed with checkpoint 250. Colab has no local Ollama or the workstation graph unless that graph is exported separately."
        )
    elif method_id == "M-ONTOLOGY":
        blockers.append(
            "ONT-01 has contracts, zero admitted documents, and no retrieval. Human admission is required before an ontology retrieval pilot."
        )
    elif method_id == "M-CHEN-PROMPT":
        blockers.append(
            "Figure 1, Table IV, and the appendix prompt strings are absent from the deposited arXiv v1 files. EXP-20261122-002 generated no drafts. Do not substitute invented prompts."
        )
    elif method_id == "M-ELICIT":
        blockers.append(
            "The paper is local. The style-vector decoder and the 1,010-feature inventory are not."
        )
    elif method_id in {"M-LOGIC", "M-PERFINE"}:
        blockers.append(
            "The method paper is not in the local library. A generic planner or refinement loop must not be labeled as this method."
        )
    return blockers


def _apr_prompt() -> str:
    path = repo_root() / "experiments/EXP-20261122-006-apr-pilot/config/apr_prompt.py"
    spec = importlib.util.spec_from_file_location("apr_prompt_existing", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    article = "Synthetic sentence used only to render the prompt template."
    return module.APR_PROMPT.format(article=article)


def load_method_config(method_id: str) -> dict:
    path = repo_root() / "handoffs" / "colab_research" / "configs" / "methods" / f"{method_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))
