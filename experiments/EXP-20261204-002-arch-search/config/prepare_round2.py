"""Build the round-2 evaluation prompts.

Uses the next 10 reserved validation posts per medium. Retrieval is cached
and train-only. These prompts were not in round 1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP / "config"))

from prepare_data import dense_for, encode, lightrag_session, render_row, save_cache, style_for  # noqa: E402
from prepare_proxy_sft import profile_text  # noqa: E402

START = 5
COUNT = 10


def main() -> None:
    import chromadb
    from chromadb.config import Settings
    from transformers import AutoTokenizer
    from host_finetune.canonical_embeddings import embed_query

    selected = json.loads((EXP / "raw/selected_posts.json").read_text(encoding="utf-8"))
    ids = json.loads((EXP / "raw/round2_ids.json").read_text(encoding="utf-8"))
    matrix = {row["id"]: row for row in json.loads((EXP / "config/matrix.json").read_text(encoding="utf-8"))}
    cache_path = EXP / "raw/retrieval_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B-Instruct", local_files_only=True)
    profile = profile_text()
    collection = chromadb.PersistentClient(
        path=str(ROOT / "host_finetune/output/chroma_lemkin_train_only"),
        settings=Settings(anonymized_telemetry=False),
    ).get_collection("lemkin_train_only")
    train_groups = {row["group_id"] for rows in selected["train"].values() for row in rows}
    panel = {medium: rows[START:START + COUNT] for medium, rows in selected["eval"].items()}
    jobs = []
    train_pool = [row for rows in selected["train"].values() for row in rows]
    for medium, rows in panel.items():
        for row in rows:
            blocked = train_groups | {row["group_id"]}
            if f"dense|{row['id']}" not in cache:
                cache[f"dense|{row['id']}"] = dense_for(collection, embed_query, row, blocked)
            if f"style|{row['id']}" not in cache:
                cache[f"style|{row['id']}"] = style_for(row, train_pool, blocked)
            jobs.append({
                "key": f"lightrag|{row['id']}",
                "query": row["request"],
                "target": row["body"],
                "blocked": blocked,
            })
    save_cache(cache)
    lightrag_session(jobs, train_groups, cache)
    save_cache(cache)
    destination = EXP / "raw/eval_round2"
    destination.mkdir(parents=True, exist_ok=True)
    for config_id in ids:
        config = matrix[config_id]
        spec = config["specialization"]
        posts = panel[spec] if spec != "joint" else [row for medium in ("blog", "linkedin", "x") for row in panel[medium]]
        encoded_rows = []
        for row in posts:
            evidence = cache.get(f"dense|{row['id']}") or []
            graph = cache.get(f"lightrag|{row['id']}") or []
            style = cache.get(f"style|{row['id']}")
            if style is None and f"style|{row['id']}" not in cache:
                style = None
            messages = render_row(row, config, profile, evidence, graph, style)
            encoded = encode(tokenizer, messages, None)
            encoded_rows.append({
                "id": row["id"],
                "medium": row["medium"],
                "request": row["request"],
                "system": next(message["content"] for message in messages if message["role"] == "system"),
                "input_ids": encoded["input_ids"],
                "prompt_len": encoded["prompt_len"],
                "evidence_texts": [] if config["retrieval"] == "none" else [item["text"] for item in (graph if config["retrieval"] == "lightrag" else evidence)],
            })
        (destination / f"{config_id}.json").write_text(json.dumps(encoded_rows), encoding="utf-8")
        print(config_id, len(encoded_rows), flush=True)
    print("round2 prompts ready", flush=True)


if __name__ == "__main__":
    main()
