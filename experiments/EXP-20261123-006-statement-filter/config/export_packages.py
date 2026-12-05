"""Write local annotation packages. Nothing is uploaded."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PACK = ROOT / "research_campaign" / "annotation_packages"
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
EDITORS = ROOT / "experiments/EXP-20261123-002-editors-style-imitation"
TINY = ROOT / "experiments/EXP-20261123-003-tinystyler"
RAFT = ROOT / "experiments/EXP-20261123-005-qwen-neutral-audit"
G1_SYSTEM = (
    "You turn passages into neutral, styleless atomic facts. Each fact should "
    "stand alone, use plain prose, and stay faithful to the passage."
)
G1_USER = (
    "Rewrite this passage as 4 to 8 standalone atomic factual statements. "
    "Capture what the passage claims (opinions become factual claims about the author/source). "
    "Keep names and entities unchanged; avoid figurative language. "
    "Output ONLY a JSON array of strings, nothing else."
)


def meta_for(ids: list[str]) -> dict[str, dict]:
    wanted = set(ids)
    found = {}
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in wanted:
            found[row["id"]] = row
    return found


def bodies_for(meta: dict[str, dict]) -> dict[str, str]:
    needed = {row["source_line"]: row["id"] for row in meta.values()}
    out = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                out[needed[index]] = json.loads(line)["content"]
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    editors_ids = json.loads((EDITORS / "metrics/audit_sample.json").read_text(encoding="utf-8"))["ids"]
    meta = meta_for(editors_ids)
    bodies = bodies_for(meta)
    labels = [json.loads(line) for line in (EXP / "metrics/statement_labels.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_doc = {}
    for row in labels:
        by_doc.setdefault(row["id"], []).append({
            "method": row["method"],
            "statement": row["statement"],
            "label": row["label"],
            "reason": row["reason"],
            "evidence": row["evidence"],
        })
    history = []
    blind = []
    for doc_id in editors_ids:
        record = meta[doc_id]
        passage = " ".join(bodies[doc_id].split()[:700])
        history.append({
            "document_id": doc_id,
            "title": record.get("title"),
            "split": record.get("split"),
            "authorship": record.get("authorship"),
            "authorship_rule": record.get("authorship_rule"),
            "source_line": record.get("source_line"),
            "passage": passage,
            "instruction_system": G1_SYSTEM,
            "instruction_user": G1_USER,
            "known_content_note": "The post is a HappyFox guest account by Shalin Jain." if doc_id == "blog:1" else "",
            "candidates": by_doc.get(doc_id, []),
        })
        blind.append({
            "document_id": doc_id,
            "title": record.get("title"),
            "split": record.get("split"),
            "authorship": record.get("authorship"),
            "passage": passage,
            "instruction_system": G1_SYSTEM,
            "instruction_user": G1_USER,
        })
    write_jsonl(PACK / "editors_audit_with_candidates.jsonl", history)
    write_jsonl(PACK / "editors_annotation_input.jsonl", blind)

    tiny_ids = json.loads((TINY / "metrics/audit_sample.json").read_text(encoding="utf-8"))["ids"]
    tiny_meta = meta_for(tiny_ids)
    tiny_bodies = bodies_for(tiny_meta)
    pegasus = {}
    for line in (TINY / "raw/pegasus_audit.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            pegasus[row["id"]] = row
    tiny_history = []
    tiny_blind = []
    for doc_id in tiny_ids:
        record = tiny_meta[doc_id]
        prior = pegasus.get(doc_id, {})
        passage = prior.get("span") or " ".join(tiny_bodies[doc_id].split()[:120])
        tiny_history.append({
            "document_id": doc_id,
            "title": record.get("title"),
            "split": record.get("split"),
            "passage": passage,
            "task": "Write a meaning-preserving paraphrase. Do not add, drop, or reverse a fact.",
            "previous_paraphrase": prior.get("paraphrase") or prior.get("output") or "",
            "previous_status": "rejected_on_reading",
        })
        tiny_blind.append({
            "document_id": doc_id,
            "title": record.get("title"),
            "split": record.get("split"),
            "passage": passage,
            "task": "Write a meaning-preserving paraphrase. Do not add, drop, or reverse a fact.",
        })
    write_jsonl(PACK / "tinystyler_audit_with_candidates.jsonl", tiny_history)
    write_jsonl(PACK / "tinystyler_annotation_input.jsonl", tiny_blind)

    raft = json.loads((RAFT / "metrics/raft_pilot_sample.json").read_text(encoding="utf-8"))
    raft_history = []
    raft_blind = []
    for index, item in enumerate(raft["examples"]):
        raft_history.append({
            "example_id": f"raft:{index:02d}",
            "oracle_id": item["oracle_id"],
            "oracle_title": item["oracle_title"],
            "oracle_sentence": item["oracle_sentence"],
            "split": "train",
            "task": "Write one question whose answer is fully supported by the sentence, and an answer that quotes the sentence.",
            "previous_question": item["question"],
            "previous_answer": item["answer"],
            "previous_status": "rejected_on_reading",
        })
        raft_blind.append({
            "example_id": f"raft:{index:02d}",
            "oracle_id": item["oracle_id"],
            "oracle_sentence": item["oracle_sentence"],
            "split": "train",
            "task": "Write one question whose answer is fully supported by the sentence, and an answer that quotes the sentence. Include every figure the sentence states.",
        })
    write_jsonl(PACK / "raft_audit_with_candidates.jsonl", raft_history)
    write_jsonl(PACK / "raft_annotation_input.jsonl", raft_blind)
    schema = {
        "editors_response": {
            "document_id": "string",
            "statements": [
                {"statement": "string", "source_span": "string", "modality": "assertion|question|quotation|hedge|conditional"}
            ],
        },
        "tinystyler_response": {"document_id": "string", "paraphrase": "string"},
        "raft_response": {"example_id": "string", "question": "string", "answer": "string", "figures": ["string"]},
        "label_values": ["neutral_correct", "correct_styled", "incorrect", "uncertain"],
    }
    (PACK / "annotation_response_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print("packages", len(history), len(tiny_blind), len(raft_blind))


if __name__ == "__main__":
    main()
