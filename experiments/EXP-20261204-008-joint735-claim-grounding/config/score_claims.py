"""Score saved Joint735 drafts with the October claim judge.

Does not load Joint735 and does not generate posts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from host_finetune.claim_judge import (  # noqa: E402
    EvidenceIndex,
    claim_prompt,
    evidence_documents,
    evidence_report,
    parse_claims,
    rag_grounding_report,
)
from host_finetune.judge_client import DEFAULT_JUDGE_MODEL  # noqa: E402
from host_finetune.numeric_grounding import evaluate_numeric_grounding  # noqa: E402
from host_finetune.rescore_evidence import judge_json, load_cache  # noqa: E402
from host_finetune.train_only_index import (  # noqa: E402
    DEFAULT_ASSIGNMENTS,
    DEFAULT_DATASET,
    DEFAULT_GOLD_DISPOSITIONS,
    load_jsonl,
)

JOINT = "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43"
INDEPENDENT = ROOT / "experiments/EXP-20261203-001-independent-architecture-eval"
INFERENCE = ROOT / "experiments/EXP-20261204-004-joint735-inference"
HYBRID = ROOT / "experiments/EXP-20261204-006-joint735-hybrid-benchmark"
CACHE_PATH = EXP / "raw/judge_cache.jsonl"
OUT_PATH = EXP / "raw/claim_judgments.jsonl"

ARM_NAME = {
    "C": "no context",
    "E": "dense",
    "J": "lightrag",
    "K": "profile + guidance",
    "L": "guidance + style + dense + lightrag",
}


def clip(text: str, limit: int = 700) -> str:
    text = " ".join((text or "").split())
    return text[:limit]


def hit_texts(block: dict | None) -> list[str]:
    if not isinstance(block, dict):
        return []
    found = []
    for hit in block.get("hits") or []:
        text = clip(hit.get("text") if isinstance(hit, dict) else "")
        if text:
            found.append(text)
    if not found:
        text = clip(block.get("text") or "")
        if text:
            found.append(text)
    return found


def load_matrix() -> dict[str, dict]:
    rows = json.loads((INFERENCE / "config/matrix.json").read_text(encoding="utf-8"))
    return {row["id"]: row for row in rows}


def architecture_name(config: dict) -> str:
    parts = []
    retrieval = config.get("retrieval") or "none"
    if retrieval == "none":
        parts.append("no retrieval")
    else:
        parts.append(retrieval)
    if config.get("style"):
        parts.append("style")
    if config.get("profile"):
        parts.append("profile")
    if config.get("format"):
        parts.append("format")
    return " + ".join(parts)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def independent_items() -> list[dict]:
    context = json.loads((INDEPENDENT / "metrics/frozen_context.json").read_text(encoding="utf-8"))["requests"]
    items = []
    for row in read_jsonl(INDEPENDENT / "raw/generations.jsonl"):
        if row.get("adapter") != "dpo735" or row.get("arm") not in ARM_NAME:
            continue
        bundle = context.get(row["key"]) or {}
        dense = hit_texts(bundle.get("dense"))
        graph = hit_texts(bundle.get("lightrag"))
        arm = row["arm"]
        passages = []
        if arm in {"E", "L"}:
            passages.extend(dense)
        if arm in {"J", "L"}:
            passages.extend(graph)
        items.append({
            "panel": "independent-20261203-historical-contract",
            "architecture": ARM_NAME[arm],
            "config_id": arm,
            "medium": row["medium"],
            "prompt_id": row["key"],
            "topic": row.get("prompt") or "",
            "draft": row.get("answer") or "",
            "retrieval_on": bool(passages),
            "retrieval_passages": passages,
            "dense_reference": dense,
            "lightrag_reference": graph,
            "style_distance": row.get("style_distance"),
            "perspective_distance": None,
            "finished": row.get("finished"),
            "platform_ok": row.get("platform_ok"),
            "lexical_joint": None,
            "generation_seconds": row.get("seconds"),
            "source_row": {"adapter": "dpo735", "arm": arm, "key": row["key"]},
        })
    return items


def inference_items() -> list[dict]:
    matrix = load_matrix()
    cache = json.loads((INFERENCE / "raw/context_cache.json").read_text(encoding="utf-8"))["prompts"]
    counterfactual = INFERENCE / "raw/counterfactual_context.json"
    if counterfactual.is_file():
        extra = json.loads(counterfactual.read_text(encoding="utf-8")).get("prompts") or {}
        cache = {**cache, **extra}
    scored = {}
    for name in (
        "scored_round1.jsonl",
        "scored_round2.jsonl",
        "scored_round3.jsonl",
        "scored_counterfactual.jsonl",
        "scored_calibrate.jsonl",
    ):
        for row in read_jsonl(INFERENCE / "raw" / name):
            scored[(row.get("panel"), row.get("config_id"), row.get("prompt_id"), row.get("medium"))] = row
    items = []
    for name in (
        "generations_round1.jsonl",
        "generations_round2.jsonl",
        "generations_round3.jsonl",
        "generations_counterfactual.jsonl",
        "generations_calibrate.jsonl",
    ):
        for row in read_jsonl(INFERENCE / "raw" / name):
            if row.get("checkpoint_hash") not in {None, JOINT}:
                continue
            config = matrix.get(row.get("config_id"))
            if config is None:
                continue
            slot = cache.get(row.get("prompt_id")) or {}
            dense = hit_texts(slot.get("dense"))
            graph = hit_texts(slot.get("lightrag"))
            passages = []
            if config.get("retrieval") == "dense":
                passages.extend(dense)
            elif config.get("retrieval") == "lightrag":
                passages.extend(graph)
            panel = row.get("panel") or row.get("stage")
            prior = scored.get((panel, row.get("config_id"), row.get("prompt_id"), row.get("medium")), {})
            items.append({
                "panel": f"joint735-inference-{panel}",
                "architecture": architecture_name(config),
                "config_id": row.get("config_id"),
                "medium": row.get("medium"),
                "prompt_id": row.get("prompt_id"),
                "topic": row.get("request") or "",
                "draft": row.get("text") or "",
                "retrieval_on": bool(passages),
                "retrieval_passages": passages,
                "dense_reference": dense,
                "lightrag_reference": graph,
                "style_distance": prior.get("style_distance"),
                "perspective_distance": prior.get("perspective_distance"),
                "finished": prior.get("finished"),
                "platform_ok": prior.get("platform_ok"),
                "lexical_joint": prior.get("joint_success"),
                "generation_seconds": row.get("seconds"),
                "source_row": {"panel": panel, "config_id": row.get("config_id"), "prompt_id": row.get("prompt_id")},
            })
    return items


def hybrid_items() -> list[dict]:
    cache = json.loads((HYBRID / "raw/context_cache.json").read_text(encoding="utf-8"))["prompts"]
    items = []
    files = [
        ("independent-20261203-production-contract", HYBRID / "raw/generations.jsonl"),
        ("northwind-production-contract", HYBRID / "raw/generations_northwind.jsonl"),
    ]
    for panel, path in files:
        for row in read_jsonl(path):
            key = row.get("key")
            slot = cache.get(key) or {}
            dense = hit_texts(slot.get("dense")) if row.get("medium") == "blog" else []
            items.append({
                "panel": panel,
                "architecture": "dense + style" if dense else "no context",
                "config_id": "hybrid-blog" if dense else "hybrid-social",
                "medium": row.get("medium"),
                "prompt_id": key,
                "topic": row.get("prompt") or row.get("request") or "",
                "draft": row.get("text") or "",
                "retrieval_on": bool(dense),
                "retrieval_passages": dense,
                "dense_reference": dense,
                "lightrag_reference": [],
                "style_distance": None,
                "perspective_distance": None,
                "finished": None,
                "platform_ok": None,
                "lexical_joint": None,
                "generation_seconds": row.get("seconds"),
                "source_row": {"key": key},
            })
    return items


def work_items() -> list[dict]:
    return independent_items() + inference_items() + hybrid_items()


def jobs_for(item: dict) -> list[tuple[str, list[str] | None, list[str]]]:
    """Historical RAG call, then same-reference evidence calls.

    Same-reference calls put the saved passages in the evidence slot and leave
    retrieval empty, including for the retrieval-on draft, so both arms use one
    label set. That result is not RAG faithfulness.
    """
    jobs = [("historical", item["retrieval_passages"] if item["retrieval_on"] else None, None)]
    if item["dense_reference"]:
        jobs.append(("same_dense", None, item["dense_reference"]))
    if item["lightrag_reference"]:
        jobs.append(("same_lightrag", None, item["lightrag_reference"]))
    return jobs


def held_out_index() -> EvidenceIndex:
    documents = evidence_documents(
        load_jsonl(DEFAULT_DATASET),
        load_jsonl(DEFAULT_ASSIGNMENTS),
        load_jsonl(DEFAULT_GOLD_DISPOSITIONS),
    )
    print(json.dumps({"held_out_documents": len(documents)}), flush=True)
    return EvidenceIndex(documents)


def finished_keys() -> set[str]:
    found = set()
    for row in read_jsonl(OUT_PATH):
        found.add(row["job_id"])
    return found


def unsupported_counts(draft: str, topic: str, passages: list[str]) -> dict:
    against_request = evaluate_numeric_grounding(draft, topic, [], enabled=True)
    against_both = evaluate_numeric_grounding(draft, topic, [], enabled=True, extra_texts=passages or None)
    return {
        "quantities_outside_request": len(against_request.get("unsupported") or []),
        "quantities_outside_request_and_injected": len(against_both.get("unsupported") or []),
    }


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    items = work_items()
    print(json.dumps({"saved_drafts": len(items)}), flush=True)
    index = held_out_index()
    cache = load_cache(CACHE_PATH)
    done = finished_keys()
    EXP.joinpath("raw").mkdir(parents=True, exist_ok=True)
    model = DEFAULT_JUDGE_MODEL
    base = "http://127.0.0.1:11434"
    written = 0
    with OUT_PATH.open("a", encoding="utf-8") as handle:
        for item in items:
            for kind, retrieval, fixed in jobs_for(item):
                job_id = "|".join((kind, item["panel"], item["config_id"], item["medium"], str(item["prompt_id"])))
                if job_id in done:
                    continue
                draft = (item["draft"] or "")[:1800]
                if kind == "historical":
                    hits = index.search(f"{item['topic']}\n{draft[:900]}", item["medium"], k=4)
                    evidence = [clip(hit.get("text") or "", 650) for hit in hits]
                else:
                    evidence = fixed or []
                parsed = judge_json(
                    claim_prompt(draft, item["topic"], retrieval, evidence),
                    model, base, 520, cache, CACHE_PATH, kind,
                )
                claims = parse_claims(parsed, retrieval is not None)
                record = {
                    "job_id": job_id,
                    "kind": kind,
                    "panel": item["panel"],
                    "architecture": item["architecture"],
                    "config_id": item["config_id"],
                    "medium": item["medium"],
                    "prompt_id": item["prompt_id"],
                    "retrieval_on": kind == "historical" and retrieval is not None,
                    "rag": rag_grounding_report(claims, retrieval is not None),
                    "evidence": evidence_report(claims, len(evidence)),
                    "n_claims": len(claims),
                    "claims": claims,
                    "judge_model": model,
                    "judge_temperature": 0,
                    "draft_chars_judged": len(draft),
                    "style_distance": item["style_distance"],
                    "perspective_distance": item["perspective_distance"],
                    "finished": item["finished"],
                    "platform_ok": item["platform_ok"],
                    "lexical_joint": item["lexical_joint"],
                    "generation_seconds": item["generation_seconds"],
                    "source_row": item["source_row"],
                    "numeric": unsupported_counts(item["draft"], item["topic"], item["retrieval_passages"]),
                    "parsed": parsed is not None,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                done.add(job_id)
                written += 1
                print(json.dumps({"wrote": job_id, "parsed": parsed is not None, "n": written}), flush=True)
                if limit and written >= limit:
                    print(json.dumps({"stopped_after": written}), flush=True)
                    return
    print(json.dumps({"wrote": written, "drafts": len(items)}), flush=True)


if __name__ == "__main__":
    main()
