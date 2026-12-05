"""Shared identities for the pipeline integration pilot. Does not train."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
CLOSEOUT = ROOT / "experiments/EXP-20261130-001-inference-closeout"
ADAPTER = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
EXPECTED_ADAPTER = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
PERSONA_PATH = ROOT / "data/persona_profile.json"
FORMAT_SPECS = ROOT / "formats/format_specs.yaml"
CHROMA_DIR = ROOT / "host_finetune/output/chroma_lemkin_train_only"
CHROMA_COLLECTION = "lemkin_train_only"
LIGHTRAG_SNAPSHOT = ROOT / "artifacts/lightrag/model_f/storage_expand_v1_snapshot"
LIGHTRAG_COPY = EXP / "raw/lightrag_query_copy"
OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
LIGHTRAG_LLM = "llama3.1:latest"
LIGHTRAG_MODE = "hybrid"
LIGHTRAG_TOP_K = 20
LIGHTRAG_NUM_CTX = 16384
EVIDENCE_BUDGET = 4
DENSE_CANDIDATES = 24
PROMPT_TOKEN_BUDGET = 2048
MAX_NEW_TOKENS = 4096
EOS_IDS = [128001, 128008, 128009]
PAD_ID = 128009
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.15

SMOKE_IDS = ["development:00", "development:04", "development:06", "development:08"]
# Chosen before any new generation. Keep the four smoke titles, then the
# lowest remaining development id in each format until each format has four.
PILOT_IDS = [
    "development:00",
    "development:01",
    "development:04",
    "development:06",
    "development:07",
    "development:08",
    "development:09",
    "development:22",
]
INSTRUCTION = "Write a blog post in the style of Jason Lemkin about: {title}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_topics(prompt_ids: list[str]) -> dict[str, dict]:
    """Development rows for the named ids only. Other families are discarded."""
    wanted = set(prompt_ids)
    found = {}
    with TOPICS.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt_id = row.get("prompt_id")
            if prompt_id not in wanted:
                continue
            if row.get("stage") != "development":
                raise SystemExit(f"{prompt_id} is not a development row")
            found[prompt_id] = row
    missing = wanted - set(found)
    if missing:
        raise SystemExit(f"missing development topics: {sorted(missing)}")
    return found


def instruction_for(title: str) -> str:
    return INSTRUCTION.format(title=title)


def informational_notes(excerpt: str) -> str:
    """Sentence notes from one excerpt. No new facts and no model call."""
    sentences = [part.strip() for part in re.findall(r"[^.!?…]+[.!?…]+", excerpt) if part.strip()]
    if not sentences:
        sentences = [excerpt.strip()] if excerpt.strip() else []
    lines = [
        "Informational notes extracted from train-owned source text.",
        "These notes are factual content. They are not a passage to continue and they are not style examples.",
    ]
    for index, sentence in enumerate(sentences, start=1):
        lines.append(f"Note {index}: {sentence}")
    return "\n".join(lines)


def messages_for(placement: str, title: str, context: str) -> list[dict]:
    """Place supplementary context without rewriting the original instruction."""
    instruction = instruction_for(title)
    body = (context or "").strip()
    if placement == "canonical":
        if body:
            raise ValueError("canonical placement does not take context")
        return [{"role": "user", "content": instruction}]
    if not body:
        raise ValueError("conditioned placement requires context")
    if placement == "before":
        return [{"role": "user", "content": body + "\n\n" + instruction}]
    if placement == "system":
        return [
            {"role": "system", "content": body},
            {"role": "user", "content": instruction},
        ]
    if placement == "notes":
        return [{"role": "user", "content": body + "\n\n" + instruction}]
    raise ValueError(placement)


def render_prompt(tokenizer, messages: list[dict]) -> tuple[str, list[int]]:
    """Match the closeout call: chat text, then the tokenizer's default special-token flag."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
    return prompt, encoded["input_ids"][0].tolist()


def boundary_report(tokenizer, prompt: str, input_ids: list[int]) -> dict:
    decoded = tokenizer.decode(input_ids, skip_special_tokens=False)
    tail = decoded[-180:]
    header = "<|start_header_id|>assistant<|end_header_id|>"
    return {
        "decoded_matches_prompt_text": decoded.strip() == prompt.strip() or prompt in decoded or decoded in prompt,
        "assistant_header_present": header in prompt,
        "ends_with_assistant_header": prompt.rstrip().endswith(header) or prompt.rstrip().endswith(header + "\n") or tail.rstrip().endswith(header) or "assistant<|end_header_id|>" in tail,
        "user_header_present": "<|start_header_id|>user<|end_header_id|>" in prompt,
        "system_header_present": "<|start_header_id|>system<|end_header_id|>" in prompt,
        "assistant_content_before_generation": False,
        "tail": tail,
        "input_tokens": len(input_ids),
        "unique_special_prefix": input_ids[:6],
    }


def continues_excerpt(answer: str, excerpt: str) -> bool:
    """True when the draft completes the supplied passage instead of starting a post.

    The stored failure mode is an excerpt cut mid-sentence. The draft then
    begins with a lowercase continuation of that fragment, or it opens with
    a word span copied from the excerpt.
    """
    stripped = (answer or "").lstrip()
    source = (excerpt or "").strip()
    if not stripped or not source:
        return False
    words = stripped.lower().split()
    opening = " ".join(words[:8] if len(words) >= 8 else words)
    if opening and opening in " ".join(source.lower().split()):
        return True
    unfinished = source[-1] not in ".!?"
    return bool(unfinished and stripped[0].islower())


def fit_context(tokenizer, placement: str, title: str, blocks: list[str]) -> dict:
    """Drop whole trailing blocks until the prompt fits. Never cut inside a block."""
    kept = [block.strip() for block in blocks if block and block.strip()]
    dropped = 0
    while True:
        context = "\n\n".join(kept)
        messages = messages_for(placement, title, context)
        _prompt, ids = render_prompt(tokenizer, messages)
        if len(ids) <= PROMPT_TOKEN_BUDGET or not kept:
            return {
                "messages": messages,
                "prompt_tokens": len(ids),
                "dropped_blocks": dropped,
                "kept_blocks": len(kept),
                "within_budget": len(ids) <= PROMPT_TOKEN_BUDGET,
            }
        kept.pop()
        dropped += 1
