"""Production writer: context-free Joint735.

The deployed inference path is the EXP-20261204-006 transformers backend:
4-bit NF4 Llama 3.1 8B, ``PeftModel``, and ``apply_chat_template(..., tokenize=True)``.
That call is the single-BOS contract. A second beginning-of-sequence token is
rejected. Stop ids are 128001 and 128009. 128008 is not a stop id.

Dense RAG, LightRAG, style exemplars, persona profiles, detailed format
guidance, and PersonaRAG are disabled in the prompt for every medium. Optional
related-source display is a separate lookup and is not an argument here.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735"
EXPECTED_DIRECTORY_HASH = "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43"
EXPECTED_WEIGHT_SHA256 = "9eff5be2ab6ad84a0ae1a48bf853dd3ac210873a10a059ffe3cd30271d09af23"
BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
BASE_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
WRITER_ID = "joint735"
CONTRACT_NAME = "production-contract.v1"
MEDIUMS = ("blog", "linkedin", "x")
MEDIUM_SYSTEM = {
    "blog": "Medium: blog.",
    "linkedin": "Medium: linkedin. Do not exceed 3000 characters.",
    "x": "Medium: x. Do not exceed 280 characters.",
}
TOTAL_SEQUENCE_LIMIT = 4096
MAX_NEW_TOKENS = {"blog": 2560, "linkedin": 768, "x": 256}
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.15
BOS_ID = 128000
STOP_IDS = (128001, 128009)
FORBIDDEN_STOP_ID = 128008
MINIMUM_NEW_TOKENS = 32
DISABLED_CONTEXT = {
    "dense_rag_prompt_injection": False,
    "lightrag_prompt_injection": False,
    "style_exemplars": False,
    "persona_profiles": False,
    "detailed_format_guidance": False,
    "personarag": False,
}
FORBIDDEN_PROMPT_MARKERS = (
    "Persona guidance",
    "Style examples",
    "Factual evidence",
    "Format instructions",
    "Graph propositions",
    "PersonaRAG",
    "Structured persona profile",
)


class ProductionContractError(ValueError):
    """The request cannot be rendered under the production contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_hash(path: Path) -> str:
    """Same directory hash used by EXP-20261204-006. Reads files. Does not load weights."""
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def adapter_identity(*, compute_hash: bool = False) -> dict:
    """Report the frozen adapter identity. Hashing reads the files and does not load the model."""
    weights = ADAPTER / "adapter_model.safetensors"
    info = {
        "writer": WRITER_ID,
        "adapter": str(ADAPTER),
        "expected_directory_hash": EXPECTED_DIRECTORY_HASH,
        "expected_weight_sha256": EXPECTED_WEIGHT_SHA256,
        "weights_present": weights.is_file(),
        "weights_loaded": False,
        "weights_modified": False,
    }
    if compute_hash and weights.is_file():
        info["weight_sha256"] = sha256_file(weights)
        info["directory_hash"] = directory_hash(ADAPTER)
        info["weight_matches"] = info["weight_sha256"] == EXPECTED_WEIGHT_SHA256
        info["directory_matches"] = info["directory_hash"] == EXPECTED_DIRECTORY_HASH
    return info


def normalize_medium(medium: str) -> str:
    key = (medium or "").strip().casefold()
    if key not in MEDIUMS:
        raise ProductionContractError(f"unsupported medium: {medium}")
    return key


def production_messages(medium: str, request: str) -> list[dict]:
    """System text is only the medium line. The user turn is the request, unchanged."""
    key = normalize_medium(medium)
    user = (request or "").strip()
    if not user:
        raise ProductionContractError("request is empty")
    system = MEDIUM_SYSTEM[key]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    assert_context_disabled(messages)
    return messages


def assert_context_disabled(messages: list[dict]) -> None:
    if any(flag for flag in DISABLED_CONTEXT.values()):
        raise ProductionContractError("production context flags must stay off")
    system = next((item["content"] for item in messages if item["role"] == "system"), "")
    user = next((item["content"] for item in messages if item["role"] == "user"), "")
    if system not in MEDIUM_SYSTEM.values():
        raise ProductionContractError("system text is not the medium line")
    for marker in FORBIDDEN_PROMPT_MARKERS:
        if marker in system or marker in user:
            raise ProductionContractError(f"prompt contains disabled context: {marker}")


def prepare_generation(medium: str, request: str, *, seed: int = 42) -> dict:
    """Build the generation plan. Retrieval text is not an input."""
    key = normalize_medium(medium)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ProductionContractError("seed must be an integer")
    messages = production_messages(key, request)
    return {
        "writer": WRITER_ID,
        "contract": CONTRACT_NAME,
        "medium": key,
        "request": messages[-1]["content"],
        "seed": seed,
        "messages": messages,
        "context": dict(DISABLED_CONTEXT),
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "repetition_penalty": REPETITION_PENALTY,
        "do_sample": True,
        "total_sequence_limit": TOTAL_SEQUENCE_LIMIT,
        "max_new_tokens_ceiling": MAX_NEW_TOKENS[key],
        "bos_token_id": BOS_ID,
        "bos_count_required": 1,
        "stop_ids": list(STOP_IDS),
        "forbidden_stop_id": FORBIDDEN_STOP_ID,
        "backend": deployed_backend_contract(),
    }


def deployed_backend_contract() -> dict:
    """The inference stack measured in EXP-20261204-006, without its blog context."""
    return {
        "library": "transformers",
        "loader": "AutoModelForCausalLM + PeftModel.from_pretrained",
        "quantization": "nf4 double quantization, bfloat16 compute",
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "chat_template": "apply_chat_template tokenize=True add_generation_prompt=True",
        "local_files_only": True,
        "context_injection": False,
    }


def prompt_token_ids(encoded) -> list[int]:
    if isinstance(encoded, dict):
        ids = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        ids = encoded["input_ids"]
    else:
        ids = encoded
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    return [int(token) for token in ids]


def encode_single_bos(tokenizer, messages: list[dict]) -> dict:
    """Match the deployed single-BOS path. Refuse a second BOS or stop id 128008."""
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    ids = prompt_token_ids(encoded)
    bos_count = ids.count(BOS_ID)
    if not ids or ids[0] != BOS_ID or bos_count != 1:
        raise ProductionContractError(
            f"template is not the single-BOS path (bos count {bos_count})"
        )
    if FORBIDDEN_STOP_ID in ids:
        raise ProductionContractError("128008 is inside the prompt")
    return {"input_ids": ids, "prompt_tokens": len(ids), "bos_count": bos_count}


def stop_ids(tokenizer=None) -> list[int]:
    chosen = set(STOP_IDS)
    extra = getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None
    if extra is not None:
        extra = int(extra)
        if extra == FORBIDDEN_STOP_ID:
            raise ProductionContractError("128008 is not a stop id")
        chosen.add(extra)
    if FORBIDDEN_STOP_ID in chosen:
        raise ProductionContractError("128008 is not a stop id")
    return sorted(chosen)


def output_budget(medium: str, prompt_tokens: int) -> int:
    key = normalize_medium(medium)
    if prompt_tokens < 1:
        raise ProductionContractError("prompt is empty")
    budget = min(MAX_NEW_TOKENS[key], TOTAL_SEQUENCE_LIMIT - prompt_tokens)
    if budget < MINIMUM_NEW_TOKENS:
        raise ProductionContractError(
            f"prompt uses {prompt_tokens} tokens and leaves {budget} new tokens. "
            "The request was not truncated."
        )
    return budget


def generation_call(plan: dict, tokenizer) -> dict:
    """Arguments for the deployed ``model.generate`` call. Does not call the model."""
    assert_context_disabled(plan["messages"])
    encoded = encode_single_bos(tokenizer, plan["messages"])
    budget = output_budget(plan["medium"], encoded["prompt_tokens"])
    eos = stop_ids(tokenizer)
    pad = getattr(tokenizer, "eos_token_id", None)
    if pad is None or int(pad) == FORBIDDEN_STOP_ID:
        pad = STOP_IDS[-1]
    return {
        "input_ids": encoded["input_ids"],
        "max_new_tokens": budget,
        "do_sample": True,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "repetition_penalty": REPETITION_PENALTY,
        "eos_token_id": eos,
        "pad_token_id": int(pad),
        "seed": plan["seed"],
        "prompt_tokens": encoded["prompt_tokens"],
        "bos_count": encoded["bos_count"],
        "sequence_limit_reduced_output": budget < plan["max_new_tokens_ceiling"],
    }


def generate_with_deployed_backend(plan: dict) -> dict:
    """Load Joint735 and generate one draft.

    Unit tests inject a generator instead of calling this. This task does not
    invoke it. The weight file is read only as a PEFT adapter.
    """
    import random

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    identity = adapter_identity(compute_hash=True)
    if not identity.get("directory_matches") or not identity.get("weight_matches"):
        raise ProductionContractError("refusing to generate because the adapter hash does not match")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    call = generation_call(plan, tokenizer)
    if not torch.cuda.is_available():
        raise ProductionContractError("CUDA is required for the deployed Joint735 backend")
    random.seed(call["seed"])
    torch.manual_seed(call["seed"])
    torch.cuda.manual_seed_all(call["seed"])
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        local_files_only=True,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(base, str(ADAPTER))
    model.eval()
    prompt = call["input_ids"]
    with torch.inference_mode():
        output = model.generate(
            input_ids=torch.tensor([prompt], device=model.device),
            max_new_tokens=call["max_new_tokens"],
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            eos_token_id=call["eos_token_id"],
            pad_token_id=call["pad_token_id"],
        )
    new_ids = [int(token) for token in output[0][len(prompt):].tolist()]
    hit_ceiling = len(new_ids) >= call["max_new_tokens"]
    stop_id = new_ids[-1] if new_ids else None
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return {
        "text": text,
        "stop_reason": "eos" if stop_id in set(STOP_IDS) and not hit_ceiling else "length",
        "hit_ceiling": hit_ceiling,
        "stop_token_id": stop_id,
        "prompt_tokens": call["prompt_tokens"],
        "new_tokens": len(new_ids),
        "max_new_tokens": call["max_new_tokens"],
        "bos_count": call["bos_count"],
        "seed": plan["seed"],
        "weights_modified": False,
    }


def run_production_generation(medium: str, request: str, *, seed: int = 42, generator=None) -> dict:
    """Generate from the production plan. ``generator`` receives the plan and no retrieved text."""
    from host_finetune.output_validation import validate_draft

    plan = prepare_generation(medium, request, seed=seed)
    if generator is None:
        generated = generate_with_deployed_backend(plan)
    else:
        generated = generator(plan)
    text = generated.get("text") if isinstance(generated, dict) else str(generated)
    if text is None:
        text = ""
    validation = validate_draft(
        plan["medium"],
        text,
        plan["request"],
        hit_ceiling=bool(generated.get("hit_ceiling")) if isinstance(generated, dict) else False,
        stop_reason=str(generated.get("stop_reason") or "unspecified") if isinstance(generated, dict) else "unspecified",
    )
    return {
        "writer": WRITER_ID,
        "draft": text,
        "medium": plan["medium"],
        "request": plan["request"],
        "seed": plan["seed"],
        "messages": plan["messages"],
        "context": plan["context"],
        "temperature": plan["temperature"],
        "top_p": plan["top_p"],
        "repetition_penalty": plan["repetition_penalty"],
        "stop_ids": plan["stop_ids"],
        "max_new_tokens": generated.get("max_new_tokens") if isinstance(generated, dict) else plan["max_new_tokens_ceiling"],
        "prompt_tokens": generated.get("prompt_tokens") if isinstance(generated, dict) else None,
        "stop_reason": generated.get("stop_reason") if isinstance(generated, dict) else None,
        "hit_ceiling": generated.get("hit_ceiling") if isinstance(generated, dict) else False,
        "bos_count": generated.get("bos_count") if isinstance(generated, dict) else None,
        "adapter_directory_hash": EXPECTED_DIRECTORY_HASH,
        "weights_modified": False,
        "related_sources_injected": False,
        "validation": validation,
        "is_production_writer": True,
        "is_checkpoint_250": False,
    }
