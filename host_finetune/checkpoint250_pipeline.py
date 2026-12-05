"""One checkpoint-250 generation path.

The default is the selected comparison setup: the QLoRA adapter at global
step 250, retrieval off, the original one-line blog prompt, temperature 0.7,
top-p 0.9, and repetition penalty 1.15. Persona text, a format specification,
train-only dense retrieval, and LightRAG are each off until their own flag
is set. This module does not call the Ollama demo in ``generate.py`` and
does not load ``llama3.1`` or ``lemkin-relabel``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from host_finetune.compare_adapters import REPETITION_PENALTY, TEMPERATURE, TOP_P
from host_finetune.lightrag_backend import DEFAULT_WORKDIR

ROOT = Path(__file__).resolve().parents[1]
EXPANDED_LIGHTRAG = ROOT / "artifacts" / "lightrag" / "model_f" / "storage_expand_v1"
CHECKPOINT = (
    ROOT
    / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
)
EXPECTED_SHA256 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
WINDOW = 4096
TRAINING_WINDOW = 16384
PERSONA_PATH = ROOT / "data" / "persona_profile.json"
FORMAT_SPECS = ROOT / "formats" / "format_specs.yaml"
OLLAMA_DEMO_MODELS = {
    "llama3.1",
    "llama3.1:latest",
    "lemkin-relabel",
    "lemkin-relabel:latest",
    "lemkin-repaired",
    "lemkin-r32",
    "lemkin-clone",
}

ONE_LINE = {
    "blog": "Write a blog post in the style of Jason Lemkin about: {topic}",
    "linkedin": "Write a LinkedIn post in the style of Jason Lemkin about: {topic}",
    "x": "Write an X post in the style of Jason Lemkin about: {topic}",
}
FORMAT_KEYS = {"blog": "blog_draft", "linkedin": "linkedin_post", "x": "x_thread"}
OCTOBER_BUDGET = {"blog": 768, "linkedin": 320, "x": 160}
PRODUCTION_BUDGET = {"blog": 2008, "linkedin": 551, "x": 160}
# October scored these one-line prompts. Only the blog prompt is the retained
# selection format. LinkedIn completion and X length were not solved later.
FORMAT_STATUS = {
    "blog": "validated_october_one_line",
    "linkedin": "scored_completion_not_validated",
    "x": "scored_length_not_validated",
}


class PipelineError(RuntimeError):
    """The request cannot be rendered or generated as asked."""


@dataclass
class GenerationRequest:
    topic: str
    medium: str = "blog"
    persona: bool = False
    format_spec: bool = False
    dense: bool = False
    lightrag: bool = False
    budget: str = "october"
    max_new_tokens: int | None = None
    temperature: float = TEMPERATURE
    top_p: float = TOP_P
    repetition_penalty: float = REPETITION_PENALTY
    seed: int = 42
    window: int = WINDOW
    persona_text: str | None = None
    format_text: str | None = None
    excerpts: list[str] | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint(path: Path = CHECKPOINT) -> str:
    """Return the adapter hash. Refuse an Ollama name or a changed file."""
    name = path.name.lower()
    if name in OLLAMA_DEMO_MODELS or str(path).lower().endswith(".gguf"):
        raise PipelineError(f"{path} is an Ollama or GGUF model, not the checkpoint-250 adapter")
    weights = path / "adapter_model.safetensors"
    if not weights.is_file():
        raise PipelineError(f"checkpoint 250 adapter weights are missing: {weights}")
    digest = sha256_file(weights)
    if digest != EXPECTED_SHA256:
        raise PipelineError(f"checkpoint 250 hash is {digest}, expected {EXPECTED_SHA256}")
    return digest


def output_budget(request: GenerationRequest) -> int:
    if request.medium not in ONE_LINE:
        raise PipelineError(f"unknown format {request.medium}")
    if request.max_new_tokens is not None:
        if request.max_new_tokens < 1:
            raise PipelineError("max_new_tokens must be positive")
        return request.max_new_tokens
    table = {"october": OCTOBER_BUDGET, "production": PRODUCTION_BUDGET}
    if request.budget not in table:
        raise PipelineError("budget must be october or production")
    return table[request.budget][request.medium]


def assert_context_fits(prompt_tokens: int, max_new_tokens: int, window: int = WINDOW) -> None:
    if prompt_tokens < 1:
        raise PipelineError("prompt is empty")
    if prompt_tokens + max_new_tokens > window:
        raise PipelineError(
            f"prompt tokens {prompt_tokens} plus max_new_tokens {max_new_tokens} exceed {window}. "
            "Context was not truncated."
        )


def _persona_block(request: GenerationRequest) -> str:
    if not request.persona:
        return ""
    text = (request.persona_text or "").strip()
    if not text:
        from generate import load_persona, summarize_persona

        text = summarize_persona(load_persona(PERSONA_PATH)).strip()
    if not text:
        raise PipelineError("persona profile was requested and is empty")
    return "Structured persona profile:\n" + text


def _format_block(request: GenerationRequest) -> str:
    if not request.format_spec:
        return ""
    text = (request.format_text or "").strip()
    if not text:
        from generate import format_spec_to_prompt, load_format_spec

        spec = load_format_spec(FORMAT_SPECS, FORMAT_KEYS[request.medium])
        text = format_spec_to_prompt(spec).strip()
    if not text:
        raise PipelineError("format specification was requested and is empty")
    return text


def render_instruction(request: GenerationRequest) -> dict:
    """Build one prompt from the flags that are on.

    Dense retrieval and LightRAG cannot both be attached. Empty retrieval
    leaves the one-line instruction unchanged. Persona and format text are
    omitted unless their flags are set.
    """
    if request.dense and request.lightrag:
        raise PipelineError("choose either train-only dense retrieval or LightRAG, not both")
    if request.medium not in ONE_LINE:
        raise PipelineError(f"unknown format {request.medium}")
    topic = (request.topic or "").strip()
    if not topic:
        raise PipelineError("topic is empty")
    base = ONE_LINE[request.medium].format(topic=topic)
    optional = [block for block in (_persona_block(request), _format_block(request)) if block]
    instruction = base if not optional else base + "\n\n" + "\n\n".join(optional)
    excerpts = [text.strip() for text in (request.excerpts or []) if text and text.strip()]
    retrieval_on = bool(request.dense or request.lightrag)
    if retrieval_on and not excerpts:
        raise PipelineError("retrieval is on and returned no excerpts")
    if excerpts and not retrieval_on:
        raise PipelineError("excerpts were supplied without a retrieval source")
    if retrieval_on:
        from host_finetune.train_only_index import format_factual_excerpts
        from host_finetune.compare_adapters import generation_closer

        factual = format_factual_excerpts(excerpts)
        instruction = instruction + "\n\n" + factual + "\n\n" + generation_closer(
            {"medium": request.medium}, topic
        )
    status = [FORMAT_STATUS[request.medium]]
    if request.persona:
        status.append("persona_profile_not_validated")
    if request.format_spec:
        status.append("format_spec_not_validated")
    if request.dense:
        status.append("dense_retrieval_scored_not_selected")
    if request.lightrag:
        status.append("lightrag_not_validated_for_checkpoint_250")
    if request.budget == "production" and request.max_new_tokens is None:
        status.append("production_budget_not_the_october_selector")
    return {
        "instruction": instruction,
        "base_instruction": base,
        "medium": request.medium,
        "retrieval": "dense" if request.dense else "lightrag" if request.lightrag else "off",
        "persona": request.persona,
        "format_spec": request.format_spec,
        "excerpt_count": len(excerpts),
        "validation_status": status,
        "max_new_tokens": output_budget(request),
        "temperature": request.temperature,
        "top_p": request.top_p,
        "repetition_penalty": request.repetition_penalty,
        "window": request.window,
        "training_window": TRAINING_WINDOW,
        "backend": "checkpoint_250_qlora",
        "ollama_demo": False,
    }


def count_prompt_tokens(tokenizer, instruction: str) -> tuple[int, str]:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    return int(encoded["input_ids"].shape[1]), prompt


def load_tokenizer(path: Path = CHECKPOINT):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.model_max_length = 10**9
    return tokenizer


def module_availability() -> dict:
    """File checks only. This does not embed, query, or load the adapter weights into GPU memory."""
    from host_finetune.rag_runtime import read_active_version, resolve_rag

    # The October dense arm used v1, lemkin_train_only, 21,193 documents.
    # rag_active.json may point at the v2 shadow. This path does not follow it.
    selected = resolve_rag("v1")
    active = read_active_version()
    default_catalog = DEFAULT_WORKDIR / "catalog.jsonl"
    expanded_catalog = EXPANDED_LIGHTRAG / "catalog.jsonl"
    default_rows = sum(1 for line in default_catalog.read_text(encoding="utf-8").splitlines() if line.strip()) if default_catalog.is_file() else 0
    expanded_rows = sum(1 for line in expanded_catalog.read_text(encoding="utf-8").splitlines() if line.strip()) if expanded_catalog.is_file() else 0
    chroma_ok = Path(selected["path"]).exists()
    return {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": verify_checkpoint(),
        "base_model_recorded": BASE_MODEL,
        "ollama_demo_models_refused": sorted(OLLAMA_DEMO_MODELS),
        "dense": {
            "available": chroma_ok,
            "version": selected["version"],
            "path": str(selected["path"]),
            "collection": selected["collection"],
            "validated_with_checkpoint_250": False,
            "active_pointer": active,
            "active_pointer_followed": False,
            "note": "Optional v1 index. The October selection used retrieval off. The active pointer is recorded and not followed.",
        },
        "lightrag": {
            "default_workdir": str(DEFAULT_WORKDIR),
            "default_catalog_rows": default_rows,
            "default_usable": False,
            "expanded_workdir": str(EXPANDED_LIGHTRAG),
            "expanded_catalog_rows": expanded_rows,
            "expanded_matches_f_source_query_catalog_bytes": expanded_catalog.is_file() and expanded_catalog.stat().st_size == (
                ROOT / "experiments/EXP-20261103-001-model-f-source-unified-panel/raw/lightrag_query/catalog.jsonl"
            ).stat().st_size,
            "live_query": False,
            "validated_with_checkpoint_250": False,
            "note": "The library default store has 3 documents and is not used. The expanded store is on disk. A live LightRAG query was not run.",
        },
        "persona_profile": str(PERSONA_PATH),
        "persona_profile_present": PERSONA_PATH.is_file(),
        "format_specs": str(FORMAT_SPECS),
        "demo_generate_py": "unchanged; still the Ollama path",
    }


def base_model_snapshot() -> str:
    """The base-model path recorded in the adapter config. This does not load weights."""
    config_path = CHECKPOINT / "adapter_config.json"
    if not config_path.is_file():
        raise PipelineError(f"adapter config is missing: {config_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    snapshot = str(payload.get("base_model_name_or_path") or "")
    if not snapshot:
        raise PipelineError("adapter config has no base_model_name_or_path")
    return snapshot


def load_adapter(window: int = WINDOW):
    """Load checkpoint 250. The caller must delete the model when finished."""
    from unsloth import FastLanguageModel

    verify_checkpoint()
    snapshot = base_model_snapshot()
    if not Path(snapshot).exists():
        raise PipelineError(
            f"The checkpoint-250 base-model snapshot is not on disk: {snapshot}. "
            "The Ollama models were not substituted."
        )
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(CHECKPOINT),
        max_seq_length=window,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    if not getattr(model, "peft_config", None):
        raise PipelineError(
            "The checkpoint directory loaded without a LoRA adapter. "
            "This is not an Ollama GGUF and it was not accepted as checkpoint 250."
        )
    return model, tokenizer


def prepare_request(request: GenerationRequest, retriever=None) -> tuple[GenerationRequest, dict, dict | None]:
    if request.dense and request.lightrag:
        raise PipelineError("choose either train-only dense retrieval or LightRAG, not both")
    if request.dense or request.lightrag:
        if retriever is None:
            raise PipelineError("retrieval was requested and no retriever was provided")
        payload = retriever(request.topic, request.medium)
        request.excerpts = [hit.get("text") or "" for hit in (payload.get("hits") or [])]
    else:
        payload = None
        request.excerpts = None
    return request, render_instruction(request), payload


def complete(model, tokenizer, request: GenerationRequest, rendered: dict, payload: dict | None) -> dict:
    """Sample one request on an already loaded adapter."""
    import torch
    from transformers import set_seed

    from host_finetune.generation_diagnostics import stop_metadata

    digest = verify_checkpoint()
    set_seed(request.seed)
    prompt_tokens, prompt = count_prompt_tokens(tokenizer, rendered["instruction"])
    assert_context_fits(prompt_tokens, rendered["max_new_tokens"], request.window)
    encoded = tokenizer(prompt, return_tensors="pt")
    model.generation_config.max_new_tokens = rendered["max_new_tokens"]
    model.generation_config.max_length = prompt_tokens + rendered["max_new_tokens"]
    input_ids = encoded["input_ids"].to(model.device)
    attention = encoded.get("attention_mask")
    if attention is not None:
        attention = attention.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention,
            max_new_tokens=rendered["max_new_tokens"],
            do_sample=True,
            temperature=request.temperature,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][input_ids.shape[1] :].tolist()
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    stopping = stop_metadata(generated, model.generation_config.eos_token_id, rendered["max_new_tokens"])
    return {
        **rendered,
        "adapter": str(CHECKPOINT),
        "adapter_sha256": digest,
        "base_model_snapshot": base_model_snapshot(),
        "seed": request.seed,
        "prompt_tokens": prompt_tokens,
        "rendered_prompt": prompt,
        "answer": answer,
        "generated_token_ids": generated,
        "retrieval_payload": payload,
        **stopping,
    }


def generate(request: GenerationRequest, retriever=None) -> dict:
    """Load the checkpoint-250 adapter and sample once.

    ``retriever``, when set, is called only because the request turned one
    retrieval source on. It must return a payload with ``hits``.
    """
    import gc

    request, rendered, payload = prepare_request(request, retriever)
    model, tokenizer = load_adapter(request.window)
    try:
        return complete(model, tokenizer, request, rendered, payload)
    finally:
        del model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate with the checkpoint-250 QLoRA adapter.")
    parser.add_argument("--topic", default="making the first sales hire")
    parser.add_argument("--format", default="blog", choices=sorted(ONE_LINE))
    parser.add_argument("--persona", action="store_true")
    parser.add_argument("--format-spec", action="store_true")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--lightrag", action="store_true")
    parser.add_argument("--budget", default="october", choices=("october", "production"))
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--generate", action="store_true", help="Load the adapter. Omit this to render only.")
    parser.add_argument("--availability", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.availability:
        print(json.dumps(module_availability(), indent=2))
        return
    request = GenerationRequest(
        topic=args.topic,
        medium=args.format,
        persona=args.persona,
        format_spec=args.format_spec,
        dense=args.dense,
        lightrag=args.lightrag,
        budget=args.budget,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        window=args.window,
    )
    if not args.generate:
        if request.dense or request.lightrag:
            raise SystemExit("rendering without --generate cannot query retrieval. Pass excerpts through generate().")
        digest = verify_checkpoint()
        rendered = render_instruction(request)
        tokenizer = load_tokenizer()
        tokens, prompt = count_prompt_tokens(tokenizer, rendered["instruction"])
        assert_context_fits(tokens, rendered["max_new_tokens"], request.window)
        print(json.dumps({**rendered, "adapter_sha256": digest, "prompt_tokens": tokens, "rendered_prompt": prompt}, indent=2))
        return
    if request.dense or request.lightrag:
        raise SystemExit(
            "Live retrieval is not launched by this command. "
            "A caller can pass a retriever to generate(). The default path stays retrieval off."
        )
    record = generate(request)
    print(record["answer"])
    print(json.dumps({key: record[key] for key in ("adapter_sha256", "validation_status", "prompt_tokens", "stop_reason", "backend")}, indent=2))


if __name__ == "__main__":
    main()
