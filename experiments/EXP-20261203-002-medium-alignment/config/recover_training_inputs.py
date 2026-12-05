"""Recover actual training rows and compare them with inference prompts.

Reads existing JSONL files. Writes only this experiment. Does not open the
quarantine ledger, does not train, and does not hash-write adapters.
"""
from __future__ import annotations

import csv
import hashlib
import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from host_finetune.llama_chat_format import (  # noqa: E402
    training_text_from_row,
    unsloth_response_markers,
)
from host_finetune.medium_guidance import assemble  # noqa: E402

EOT = 128009
AMOUNT = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:k|m|b|million|billion)?", re.I)
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
DPO735 = ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735"
EXPECTED = {
    "pass2": "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a",
    "dpo735": "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43",
}

CATEGORIES = (
    "complete_blog",
    "dear_saastr",
    "qa",
    "article_opening",
    "article_continuation",
    "context_free_x",
    "context_free_linkedin",
    "topic_conditioned_x",
    "topic_conditioned_linkedin",
    "persona_profile",
    "medium_guidance",
    "style_examples",
    "dense_retrieval",
    "content_realization",
    "required_facts",
    "distractors",
    "missing_information",
    "graph_propositions",
    "combined_context",
    "counterfactual",
    "context_exercise",
    "undifferentiated_style",
)

CAMPAIGNS = [
    ("original_qlora", "Original QLoRA", "host_finetune/data/dataset.jsonl", "alpaca",
     "host_finetune/finetune.py formats instruction/input/output with apply_chat_template add_generation_prompt=False, then unsloth train_on_responses_only."),
    ("relabel_qlora", "Relabeled QLoRA", "experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl", "alpaca",
     "EXP-20261003-005 trained this file. Same Alpaca chat path as finetune.py."),
    ("checkpoint_250", "Checkpoint 250", "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl", "alpaca",
     "Execution dataset for the multitask run that reached global step 250."),
    ("all_blog", "All-blog specialist", "experiments/EXP-20261117-006-all-blog-sft/FROZEN_TRAINING_MANIFEST.jsonl", "auto",
     "Frozen manifest for EXP-20261117-006. Chat rendering is recorded only when the row has messages or an instruction."),
    ("continued_sft_pass2", "Continued SFT from pass 2", "experiments/EXP-20261201-003-mixed-sft/raw/authentic.jsonl", "auto",
     "EXP-20261201-003 authentic mixture. The run started from a copy of pass 2 and was not promoted."),
    ("fresh_joint_005", "Fresh joint SFT, first curriculum", "experiments/EXP-20261201-005-joint-curriculum/raw/joint.jsonl", "messages",
     "EXP-20261201-005. New LoRA from the pinned base. Not promoted."),
    ("fresh_joint_006", "Fresh joint SFT, targeted curriculum", "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl", "messages",
     "EXP-20261201-006. New LoRA from the pinned base. Step 120 is the parent of the later coverage runs."),
    ("coverage_sft", "Full coverage SFT", "experiments/EXP-20261202-001-writing-convergence/raw/coverage_curriculum.jsonl", "messages",
     "Packed to 14,525 rows at 2,048 tokens. Interleaved SFT reused this curriculum and did not write a second JSONL."),
    ("dpo_579", "DPO step 579", "experiments/EXP-20261202-001-writing-convergence/raw/preference_pairs.jsonl", "dpo",
     "Beta 0.1, learning rate 5e-7, started from coverage step 3632. Reference log-probabilities were computed on that start checkpoint before the update."),
    ("dpo_735", "DPO step 735", "experiments/EXP-20261202-002-interleaved-sft/raw/preference_pairs.jsonl", "dpo",
     "Beta 0.1, learning rate 5e-7, started from interleaved step 3632. Reference log-probabilities were computed on that start checkpoint."),
    ("dpo_114", "Targeted 114-pair social DPO", "experiments/EXP-20261202-005-social-topic-dpo/SOCIAL_TOPIC_PREFERENCE_DATASET.jsonl", "dpo",
     "Beta 0.1, learning rate 2e-7, started from a copy of step 735. The frozen reference is step 735. The original step 735 directory was not the write target."),
]

HISTORICAL_DPO = [
    ("dpo_authentic_base", "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl",
     "EXP-20261124 authentic DPO, base-model reference arm."),
    ("dpo_authentic_cp250", "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_checkpoint250.jsonl",
     "EXP-20261124 authentic DPO, checkpoint-250 reference arm."),
    ("dpo_content_matched", "experiments/EXP-20261126-004-dpo-content-matched/raw/pairs.jsonl",
     "EXP-20261126 content-matched DPO."),
    ("dpo_full_blog", "experiments/EXP-20261127-007-dpo-full-blog/raw/pairs.jsonl",
     "EXP-20261127 full-blog DPO."),
    ("dpo_multitask_pass2", "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/pairs.jsonl",
     "Pairs for the multitask DPO run whose step 8000 adapter is pass 2."),
    ("dpo_scale_128", "experiments/EXP-20261127-005-dpo-scale-128/raw/pairs.jsonl",
     "EXP-20261127 128-pair scale run."),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def clip(text: str, limit: int = 1800) -> str:
    raw = text or ""
    if len(raw) <= limit:
        return raw
    return raw[:limit] + f"\n...[truncated in the markdown view, {len(raw)} characters in the JSONL record]"


def fence(text: str) -> str:
    body = (text or "").replace("```", "'''")
    return "```text\n" + body + "\n```"


def messages_of(row: dict) -> list[dict]:
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        return messages
    if row.get("instruction") is not None or row.get("prompt") is not None:
        content = row.get("instruction") or row.get("prompt") or ""
        extra = (row.get("input") or "").strip()
        if extra:
            content = f"{content}\n\n{extra}"
        return [{"role": "user", "content": content}]
    return []


def output_of(row: dict) -> str:
    for key in ("output", "chosen", "completion", "text", "body"):
        if isinstance(row.get(key), str) and row.get(key):
            return row[key]
    return ""


def system_user(row: dict) -> tuple[str, str]:
    system, user = [], []
    for message in messages_of(row):
        role = message.get("role")
        content = message.get("content") or ""
        if role == "system":
            system.append(content)
        elif role == "user":
            user.append(content)
    return "\n\n".join(system), "\n\n".join(user)


def categories_for(row: dict) -> set[str]:
    system, user = system_user(row)
    blob = f"{system}\n{user}".casefold()
    kind = str(row.get("kind") or row.get("task") or row.get("sft_role") or "").casefold()
    medium = str(row.get("medium") or row.get("source") or "").casefold()
    found: set[str] = set()
    if kind in {"guided", "medium_guidance"} or "do not add a heading template" in blob or "do not exceed 280 characters" in blob:
        found.add("medium_guidance")
    if kind == "style" or "style example" in blob or "optional style example" in blob:
        found.add("style_examples")
    if kind == "dense" or "retrieved note" in blob or "factual excerpts" in blob or "[excerpt" in blob:
        found.add("dense_retrieval")
    if kind == "realization" or "target-derived content realization" in blob or "supplied figures" in blob:
        found.add("content_realization")
    if "must include these figures" in blob or "use these supplied figures" in blob or "use this supplied figure" in blob or "use the supplied figures" in blob:
        found.add("required_facts")
    if kind == "counterfactual" or "counterfactual" in blob:
        found.add("counterfactual")
    if "persona profile for jason lemkin" in blob:
        found.add("persona_profile")
    if "distractor" in blob:
        found.add("distractors")
    if "missing information" in blob or "evidence is missing" in blob or "if the figure is not supplied" in blob:
        found.add("missing_information")
    if "graph proposition" in blob or "lightrag" in blob or "catalog note" in blob:
        found.add("graph_propositions")
    if kind in {"capability", "record"} or "context exercise" in blob:
        found.add("context_exercise")
    contextual = found & {
        "medium_guidance", "style_examples", "dense_retrieval", "content_realization",
        "required_facts", "counterfactual", "persona_profile", "distractors",
        "missing_information", "graph_propositions", "context_exercise",
    }
    if len(contextual) >= 2:
        found.add("combined_context")
    topicish = kind == "topic"
    placeholder_x = "about: a sharp saas observation" in blob
    placeholder_li = "about: a saas founder takeaway" in blob
    if medium in {"x", "twitter"}:
        if placeholder_x and not topicish:
            found.add("context_free_x")
        else:
            found.add("topic_conditioned_x")
    elif "write an x post" in blob or "write a tweet" in blob:
        found.add("context_free_x" if placeholder_x and not topicish else "topic_conditioned_x")
    if medium == "linkedin":
        if placeholder_li and not topicish:
            found.add("context_free_linkedin")
        else:
            found.add("topic_conditioned_linkedin")
    elif "linkedin post" in blob and medium not in {"blog", "dear_saastr", "qa", "opening", "continuation"}:
        found.add("context_free_linkedin" if placeholder_li and not topicish else "topic_conditioned_linkedin")
    if medium == "qa":
        found.add("qa")
    if medium == "opening" or kind == "opening":
        found.add("article_opening")
    if medium == "continuation" or kind == "continuation":
        found.add("article_continuation")
    if medium == "dear_saastr" or (medium == "blog" and "dear saastr" in blob and "article_opening" not in found):
        found.add("dear_saastr")
    if medium in {"blog", "blogs"} or kind in {"complete_article", "complete"}:
        if not ({"dear_saastr", "qa", "article_opening", "article_continuation"} & found):
            found.add("complete_blog")
    elif "write a blog post" in blob and not found.intersection({"dear_saastr", "qa", "article_opening", "article_continuation", "complete_blog"}):
        found.add("complete_blog")
    if user.casefold().strip().startswith("write in the style of jason lemkin about:") and not found.intersection({
        "complete_blog", "context_free_x", "context_free_linkedin", "topic_conditioned_x",
        "topic_conditioned_linkedin", "article_opening", "article_continuation", "qa",
    }):
        found.add("undifferentiated_style")
    return found


def dependence(row: dict) -> dict:
    system, user = system_user(row)
    output = output_of(row)
    amounts = AMOUNT.findall(user)
    unique = []
    for amount in amounts:
        token = " ".join(amount.split())
        if token not in unique:
            unique.append(token)
    present = [token for token in unique if token.replace(" ", "") in output.replace(" ", "") or token in output]
    return {
        "supplied_amounts": unique[:12],
        "amounts_in_output": len(present),
        "amounts_supplied": len(unique),
    }


def iter_rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if line.strip():
                yield line_no, json.loads(line)


def summarize_campaign(campaign_id: str, title: str, relative: str, kind: str, provenance: str) -> dict:
    path = ROOT / relative
    report = {
        "id": campaign_id,
        "title": title,
        "path": relative,
        "exists": path.is_file(),
        "provenance": provenance,
        "format": kind,
    }
    if not path.is_file():
        report["unavailable"] = True
        report["categories"] = {name: 0 for name in CATEGORIES}
        return report
    report["sha256"] = sha256_file(path)
    report["bytes"] = path.stat().st_size
    counts = Counter()
    mediums = Counter()
    kinds = Counter()
    examples = {}
    persona_output = {}
    identical = Counter()
    compared = Counter()
    amount_hits = Counter()
    amount_rows = Counter()
    prompt_variants = Counter()
    rows = 0
    supervised_sum = 0
    supervised_rows = 0
    keys = None
    for line_no, row in iter_rows(path):
        rows += 1
        if keys is None:
            keys = sorted(row.keys())
        medium = str(row.get("medium") or row.get("source") or "")
        label = str(row.get("kind") or row.get("task") or row.get("sft_role") or "")
        mediums[medium or "(none)"] += 1
        kinds[label or "(none)"] += 1
        found = categories_for(row)
        for name in found:
            counts[name] += 1
            if name not in examples:
                system, user = system_user(row)
                examples[name] = {
                    "line": line_no,
                    "id": row.get("id"),
                    "kind": row.get("kind") or row.get("task") or row.get("sft_role"),
                    "medium": row.get("medium") or row.get("source"),
                    "task": row.get("task"),
                    "source_document_id": row.get("source_document_id") or row.get("source_line"),
                    "group_id": row.get("group_id"),
                    "context_origin": row.get("context_origin"),
                    "target_origin": row.get("target_origin"),
                    "system": system,
                    "user": user,
                    "output": output_of(row),
                    "messages": messages_of(row),
                    "categories": sorted(found),
                    "raw_keys": sorted(row.keys()),
                }
        if str(row.get("kind") or "") == "persona":
            persona_output[(row.get("group_id"), row.get("medium"))] = output_of(row)
        if row.get("supervised_tokens") is not None:
            supervised_sum += int(row["supervised_tokens"])
            supervised_rows += 1
        if medium in {"x", "linkedin"} and str(row.get("kind") or row.get("task") or "") in {"persona", "complete_short", ""}:
            _system, user = system_user(row)
            prompt_variants[user.strip()[:180]] += 1
    for line_no, row in iter_rows(path):
        label = str(row.get("kind") or "")
        if label not in {"guided", "style", "dense", "realization", "counterfactual"}:
            continue
        key = (row.get("group_id"), row.get("medium"))
        if key not in persona_output:
            continue
        compared[label] += 1
        if output_of(row) == persona_output[key]:
            identical[label] += 1
        dep = dependence(row)
        if dep["amounts_supplied"]:
            amount_rows[label] += 1
            if dep["amounts_in_output"] == dep["amounts_supplied"]:
                amount_hits[label] += 1
    report.update({
        "rows": rows,
        "keys": keys,
        "media": dict(mediums),
        "kinds": dict(kinds),
        "categories": {name: counts.get(name, 0) for name in CATEGORIES},
        "examples": examples,
        "identical_to_persona": dict(identical),
        "compared_with_persona": dict(compared),
        "amount_rows": dict(amount_rows),
        "amount_hits": dict(amount_hits),
        "top_prompts": prompt_variants.most_common(6),
        "stored_supervised_tokens": supervised_sum,
        "stored_supervised_rows": supervised_rows,
    })
    return report


def summarize_dpo(campaign_id: str, relative: str, provenance: str) -> dict:
    path = ROOT / relative
    report = {"id": campaign_id, "path": relative, "provenance": provenance, "exists": path.is_file()}
    if not path.is_file():
        report["unavailable"] = True
        return report
    report["sha256"] = sha256_file(path)
    media = Counter()
    corruptions = Counter()
    kinds = Counter()
    supplied = Counter()
    context_hits = Counter()
    rows = 0
    example = None
    examples_by_kind = {}
    context_rows = 0
    markers = {
        "style_example": ("style example", "optional style example"),
        "medium_guidance": ("do not add a heading template", "do not exceed 280"),
        "dense": ("retrieved note", "factual excerpts", "[excerpt"),
        "required_facts": ("supplied figure", "must include"),
        "persona_profile": ("persona profile",),
        "graph": ("lightrag", "catalog note", "graph proposition"),
        "distractor": ("distractor",),
        "missing": ("missing information", "evidence is missing"),
        "previous_section": ("previous section",),
    }
    for line_no, row in iter_rows(path):
        rows += 1
        prompt = str(row.get("prompt") or row.get("instruction") or "")
        folded = prompt.casefold()
        media[str(row.get("medium") or row.get("source") or "(none)")] += 1
        corruptions[str(row.get("corruption") or row.get("category") or "(none)")] += 1
        kind_name = str(row.get("kind") or "(none)")
        kinds[kind_name] += 1
        supplied[str(row.get("prompt_has_supplied_figures"))] += 1
        if kind_name not in examples_by_kind:
            examples_by_kind[kind_name] = {
                "line": line_no,
                "id": row.get("id"),
                "medium": row.get("medium"),
                "kind": kind_name,
                "corruption": row.get("corruption") or row.get("category"),
                "prompt": prompt,
                "chosen": row.get("chosen") or "",
                "rejected": row.get("rejected") or "",
            }
        hit = False
        for name, needles in markers.items():
            if any(needle in folded for needle in needles):
                context_hits[name] += 1
                hit = True
        if hit:
            context_rows += 1
        if example is None:
            example = {
                "line": line_no,
                "id": row.get("id"),
                "medium": row.get("medium"),
                "corruption": row.get("corruption") or row.get("category"),
                "prompt": prompt,
                "chosen": row.get("chosen") or "",
                "rejected": row.get("rejected") or "",
                "keys": sorted(row.keys()),
                "reference_fields": {key: row.get(key) for key in row if "ref" in key.casefold() or "beta" in key.casefold()},
            }
    report.update({
        "rows": rows,
        "media": dict(media),
        "by_label": dict(corruptions),
        "by_kind": dict(kinds),
        "supplied_figures": dict(supplied),
        "context_marker_rows": dict(context_hits),
        "context_conditioned_rows": context_rows,
        "example": example,
        "examples_by_kind": examples_by_kind,
    })
    return report


def load_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    tokenizer.model_max_length = 10**9
    return tokenizer


def ids_of(encoded) -> list[int]:
    if hasattr(encoded, "keys"):
        return list(encoded["input_ids"])
    return list(encoded)


def token_report(tokenizer, messages: list[dict], output: str) -> dict:
    prompt_messages = [message for message in messages if message.get("role") != "assistant"]
    if not prompt_messages:
        prompt_messages = [{"role": "user", "content": ""}]
    direct = ids_of(tokenizer.apply_chat_template(prompt_messages, tokenize=True, add_generation_prompt=True))
    answer = tokenizer(output or "", add_special_tokens=False)["input_ids"] + [EOT]
    full_ids = direct + answer
    rendered = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    historical = None
    if len(prompt_messages) == 1 and prompt_messages[0].get("role") == "user":
        historical_text = training_text_from_row(tokenizer, prompt_messages[0]["content"], "", output or "")
        historical_ids = tokenizer(historical_text, add_special_tokens=False)["input_ids"]
        _instruction, response = unsloth_response_markers(tokenizer)
        marker_at = historical_text.rfind(response)
        prefix = historical_text[: marker_at + len(response)] if marker_at >= 0 else ""
        prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"] if prefix else []
        historical = {
            "full_tokens": len(historical_ids),
            "prefix_tokens": len(prefix_ids),
            "supervised_tokens": len(historical_ids) - len(prefix_ids) if prefix_ids and historical_ids[: len(prefix_ids)] == prefix_ids else None,
            "prefix_matches": bool(prefix_ids) and historical_ids[: len(prefix_ids)] == prefix_ids,
            "equals_direct_plus_answer": historical_ids == full_ids,
        }
    labels = [-100] * len(direct) + answer
    return {
        "prompt_tokens": len(direct),
        "supervised_tokens": len(answer),
        "total_tokens": len(full_ids),
        "within_2048": len(full_ids) <= 2048,
        "bos_count": full_ids.count(128000),
        "first_ids": full_ids[:8],
        "boundary_ids": full_ids[max(0, len(direct) - 4): len(direct) + 4],
        "masked_prompt_tokens": labels[: len(direct)].count(-100),
        "supervised_preview": answer[:8],
        "rendered_prompt_tail": rendered[-240:],
        "historical_full_string": historical,
    }


def packed_coverage() -> dict:
    path = ROOT / "experiments/EXP-20261202-001-writing-convergence/metrics/coverage_packed.pkl"
    if not path.is_file():
        return {"available": False}
    rows = pickle.loads(path.read_bytes())
    supervised = sum(int(row.get("supervised") or 0) for row in rows)
    prompt = sum(int(row.get("prompt_len") or 0) for row in rows)
    by_kind = Counter(str(row.get("kind")) for row in rows)
    by_medium = Counter(str(row.get("medium")) for row in rows)
    return {
        "available": True,
        "rows": len(rows),
        "supervised_tokens": supervised,
        "prompt_tokens": prompt,
        "kinds": dict(by_kind),
        "media": dict(by_medium),
        "sample_keys": sorted(rows[0].keys()) if rows else [],
    }


def inference_side(medium: str, user: str, style_text: str, dense_text: str) -> dict:
    guidance = assemble(medium if medium in {"blog", "dear_saastr", "qa", "opening", "continuation", "x", "linkedin"} else "blog")
    persona = (
        "Persona profile for Jason Lemkin. Use it as voice context, not as a request to quote it.\n"
        "Core topics: [from persona_profile_mapped.json]\nCharacteristic vocabulary: [from that file]"
    )
    style = "Style example from a different post. Do not copy it.\n\n" + (style_text or "[style text]")
    dense = "Train-only retrieved note. Use it as evidence, not as wording to copy.\n\n" + (dense_text or "[retrieved note]")
    return {
        "context_free": {"system": "", "user": user, "roles": "user only; default Llama 3.1 system is inserted by the chat template"},
        "medium_guidance": {"system": guidance, "user": user},
        "style_examples": {"system": guidance + "\n\n" + style if guidance else style, "user": user},
        "dense_retrieval": {"system": dense, "user": user},
        "persona_profile": {"system": persona, "user": user},
        "combined_context": {
            "system": "\n\n".join(part for part in (guidance, style, dense, "Stored catalog note.\n\n[LightRAG note]") if part),
            "user": user,
        },
    }


def grade(name: str, rows: int, identical_share: float | None, inference_match: bool, dependence_share: float | None) -> str:
    if rows <= 0:
        return "D"
    if not inference_match:
        return "E"
    if identical_share is not None and identical_share >= 0.8:
        return "C"
    if dependence_share is not None and dependence_share >= 0.8:
        return "A"
    if name.startswith("topic_conditioned") or name in {"context_free_blog", "complete_blog", "undifferentiated_style", "dear_saastr", "qa", "article_opening", "article_continuation"}:
        return "A"
    return "B"


def write_reports(campaigns: list[dict], dpo_reports: list[dict], packed: dict, hashes: dict, token_examples: dict) -> None:
    metrics = EXP / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    (metrics / "campaign_census.json").write_text(
        json.dumps({"campaigns": campaigns, "dpo": dpo_reports, "packed": packed, "adapter_hashes": hashes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    records = []
    lines = [
        "# Actual training input examples",
        "",
        "Every excerpt below is copied from a stored training JSONL row. Truncation is marked in the excerpt. The complete selected rows are in `metrics/representative_rows.jsonl`.",
        "",
        f"Pass 2 directory hash matches the frozen value: {hashes.get('pass2_ok')}. Step 735 directory hash matches the frozen value: {hashes.get('dpo735_ok')}.",
        "",
        "Token masks use the later training contract: `apply_chat_template(..., add_generation_prompt=True)` on the prompt messages, then the answer tokens plus end-of-turn id 128009. Prompt tokens are the masked prefix. The historical Alpaca trainer instead rendered user and assistant together with `add_generation_prompt=False` and masked with `train_on_responses_only`. Where those two encodings were compared, the result is in the token block.",
        "",
        "Interleaved SFT did not have its own JSONL. It visited the coverage curriculum in `experiments/EXP-20261202-001-writing-convergence/audit/PROPOSED_INTERLEAVED_ORDER.csv`.",
        "",
    ]
    if packed.get("available"):
        lines.append(
            f"Coverage packed rows: {packed['rows']}. Supervised tokens: {packed['supervised_tokens']}. Prompt tokens: {packed['prompt_tokens']}. Kinds: {packed['kinds']}."
        )
        lines.append("")
    for campaign in campaigns:
        lines.append(f"## {campaign['title']}")
        lines.append("")
        lines.append(campaign["provenance"])
        lines.append("")
        if not campaign.get("exists"):
            lines.append(f"Unavailable. Expected path `{campaign['path']}` is not on disk.")
            lines.append("")
            continue
        lines.append(
            f"Path `{campaign['path']}`. Rows: {campaign['rows']}. SHA-256: `{campaign['sha256']}`."
            + (
                f" Stored supervised-token field sums to {campaign['stored_supervised_tokens']} across {campaign['stored_supervised_rows']} rows."
                if campaign.get("stored_supervised_rows")
                else ""
            )
        )
        lines.append("")
        lines.append("Category counts. Zero means that category was absent from this file.")
        lines.append("")
        lines.append("| Category | Rows |")
        lines.append("|---|---:|")
        for name, count in campaign["categories"].items():
            lines.append(f"| {name} | {count} |")
        lines.append("")
        if campaign.get("identical_to_persona"):
            lines.append(
                "Rows whose output string equals the context-free persona row with the same group id and medium: "
                + json.dumps({
                    key: {
                        "identical": campaign["identical_to_persona"].get(key, 0),
                        "compared": campaign["compared_with_persona"].get(key, 0),
                    }
                    for key in sorted(set(campaign["identical_to_persona"]) | set(campaign["compared_with_persona"]))
                })
            )
            lines.append("")
        if campaign.get("top_prompts"):
            lines.append("Most common short social prompts in this file:")
            lines.append("")
            for text, count in campaign["top_prompts"]:
                lines.append(f"- {count} rows: {text}")
            lines.append("")
        for name in CATEGORIES:
            example = campaign.get("examples", {}).get(name)
            if not example:
                continue
            record_id = f"{campaign['id']}:{name}:{example['line']}"
            token = token_examples.get(record_id)
            record = {"record_id": record_id, "campaign": campaign["id"], "category": name, **example, "tokens": token}
            records.append(record)
            lines.append(f"### {name}")
            lines.append("")
            lines.append(f"Record `{record_id}`. Line {example['line']}. Kind `{example['kind']}`. Medium `{example['medium']}`.")
            if example.get("system"):
                lines.append("")
                lines.append("System message:")
                lines.append("")
                lines.append(fence(clip(example["system"])))
            lines.append("")
            lines.append("User message:")
            lines.append("")
            lines.append(fence(clip(example["user"])))
            lines.append("")
            lines.append("Supervised output:")
            lines.append("")
            lines.append(fence(clip(example["output"], 1400)))
            if token:
                lines.append("")
                lines.append(
                    f"Direct-pack tokens: prompt {token['prompt_tokens']}, supervised {token['supervised_tokens']}, total {token['total_tokens']}, inside 2048: {token['within_2048']}, BOS count {token['bos_count']}."
                )
                if token.get("historical_full_string"):
                    lines.append(f"Historical full-string comparison: {json.dumps(token['historical_full_string'])}.")
            lines.append("")
        absent = [name for name, count in campaign["categories"].items() if count == 0]
        lines.append("Absent from this file: " + ", ".join(absent) + ".")
        lines.append("")

    lines.append("## Historical DPO files")
    lines.append("")
    for report in dpo_reports:
        lines.append(f"### {report['id']}")
        lines.append("")
        lines.append(report["provenance"])
        lines.append("")
        if not report.get("exists"):
            lines.append(f"Unavailable. `{report['path']}` is not on disk.")
            lines.append("")
            continue
        lines.append(
            f"Path `{report['path']}`. Pairs: {report['rows']}. SHA-256: `{report['sha256']}`. "
            f"Context-marker rows: {report['context_conditioned_rows']}."
        )
        lines.append("")
        lines.append(f"Media: {json.dumps(report['media'])}.")
        lines.append("")
        lines.append(f"Labels: {json.dumps(report['by_label'])}.")
        lines.append("")
        lines.append(f"Stored kind counts: {json.dumps(report.get('by_kind') or {})}.")
        lines.append("")
        lines.append(f"prompt_has_supplied_figures: {json.dumps(report.get('supplied_figures') or {})}.")
        lines.append("")
        lines.append(f"Context markers inside the prompt string: {json.dumps(report['context_marker_rows'])}.")
        if report["id"] == "dpo_579":
            lines.append("")
            lines.append("The file contains 580 constructed pairs. The EXP-20261202-001 ledger records 579 trained pairs.")
        example = report.get("example") or {}
        if example:
            lines.append("")
            lines.append("Prompt:")
            lines.append("")
            lines.append(fence(clip(example.get("prompt") or "")))
            lines.append("")
            lines.append("Chosen:")
            lines.append("")
            lines.append(fence(clip(example.get("chosen") or "", 1000)))
            lines.append("")
            lines.append("Rejected:")
            lines.append("")
            lines.append(fence(clip(example.get("rejected") or "", 1000)))
            lines.append("")
            lines.append(f"Reference-related fields stored on the row: {json.dumps(example.get('reference_fields') or {})}.")
            lines.append("")
    (EXP / "ACTUAL_TRAINING_INPUT_EXAMPLES.md").write_text("\n".join(lines), encoding="utf-8")
    with (metrics / "representative_rows.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    dpo_lines = [
        "# DPO context exposure",
        "",
        "A row is counted as context-conditioned when its stored prompt contains a style example, medium-guidance sentence, retrieved note, supplied-figure instruction, persona profile, graph or catalog note, distractor, missing-evidence instruction, or a previous-section continuation. The reference policy is the checkpoint named in the training script. These JSONL rows do not store a separate reference-model path.",
        "",
        f"Adapter hashes. Pass 2 unchanged: {hashes.get('pass2_ok')}. Step 735 unchanged: {hashes.get('dpo735_ok')}.",
        "",
    ]
    for report in dpo_reports:
        if not report.get("exists"):
            dpo_lines.append(f"- {report['id']}: unavailable.")
            continue
        share = report["context_conditioned_rows"] / report["rows"] if report["rows"] else 0
        dpo_lines.append(
            f"- {report['id']}: {report['rows']} pairs, {report['context_conditioned_rows']} context-marker prompts ({share:.3f}). {report['provenance']}"
        )
    focus = next((item for item in dpo_reports if item["id"] == "dpo_735"), None)
    dpo_lines.extend(["", "## Step 735", ""])
    if focus and focus.get("exists"):
        dpo_lines.append(
            f"The constructed file contains {focus['rows']} rows and {focus['context_conditioned_rows']} prompts with an evidence, guidance, style, or continuation marker. "
            f"Kind counts are {json.dumps(focus.get('by_kind') or {})}. Topic rows put a taxonomy label in the about-slot and do not attach retrieved evidence. "
            "The trained update packed 735 of these pairs. It did not continue the coverage curriculum's system-message guidance, style examples, or dense notes as a main objective."
        )
        dpo_lines.append("")
        dpo_lines.append(
            "The JSONL has 740 constructed pairs. The training log in EXP-20261202-002 RESULTS.md records 735 packed pairs; pairs over the 2,048-token limit were not trained. "
            f"Of the constructed rows, prompt_has_supplied_figures is {json.dumps(focus.get('supplied_figures') or {})} and kind counts are {json.dumps(focus.get('by_kind') or {})}."
        )
        dpo_lines.append("")
        dpo_lines.append(f"Marker counts: {json.dumps(focus['context_marker_rows'])}.")
        dpo_lines.append("")
        dpo_lines.append(f"Medium counts: {json.dumps(focus['media'])}.")
        dpo_lines.append("")
        dpo_lines.append(f"Corruption or category counts: {json.dumps(focus['by_label'])}.")
    else:
        dpo_lines.append("The 735-pair file was unavailable.")
    (EXP / "DPO_CONTEXT_EXPOSURE_AUDIT.md").write_text("\n".join(dpo_lines) + "\n", encoding="utf-8")


def write_matrix(campaigns: list[dict]) -> None:
    coverage = next((item for item in campaigns if item["id"] == "coverage_sft"), None)
    joint = next((item for item in campaigns if item["id"] == "fresh_joint_006"), None)
    rows = []
    components = [
        ("context_free_blog", "complete_blog", "persona", True),
        ("context_free_x", "context_free_x", "persona", False),
        ("context_free_linkedin", "context_free_linkedin", "persona", False),
        ("topic_conditioned_x", "topic_conditioned_x", "topic", True),
        ("topic_conditioned_linkedin", "topic_conditioned_linkedin", "topic", True),
        ("medium_guidance", "medium_guidance", "guided", True),
        ("style_examples", "style_examples", "style", False),
        ("dense_retrieval", "dense_retrieval", "dense", False),
        ("content_realization", "content_realization", "realization", False),
        ("required_facts", "required_facts", "realization", False),
        ("counterfactual", "counterfactual", "counterfactual", False),
        ("persona_profile", "persona_profile", None, False),
        ("distractors", "distractors", None, False),
        ("missing_information", "missing_information", None, False),
        ("graph_propositions", "graph_propositions", None, False),
        ("combined_context", "combined_context", None, False),
    ]
    for campaign in campaigns:
        if not campaign.get("exists"):
            for component, _category, _kind, _match in components:
                rows.append({
                    "campaign": campaign["id"],
                    "component": component,
                    "status": "unavailable",
                    "rows": 0,
                    "identical_share": "",
                    "note": "source file unavailable",
                })
            continue
        for component, category, kind, inference_match in components:
            count = campaign["categories"].get(category, 0)
            compared = campaign.get("compared_with_persona", {}).get(kind or "", 0) if kind else 0
            identical = campaign.get("identical_to_persona", {}).get(kind or "", 0) if kind else 0
            share = (identical / compared) if compared else None
            amount_rows = campaign.get("amount_rows", {}).get(kind or "", 0) if kind else 0
            amount_hits = campaign.get("amount_hits", {}).get(kind or "", 0) if kind else 0
            dependence_share = (amount_hits / amount_rows) if amount_rows else None
            match = inference_match
            note = ""
            if component == "context_free_x":
                prompts = campaign.get("top_prompts") or []
                placeholder = any("a sharp SaaS observation" in text for text, _count in prompts)
                match = not placeholder
                note = "Training user slot is the placeholder 'a sharp SaaS observation' on the dominant rows." if placeholder else "No dominant placeholder prompt was recorded."
            if component == "context_free_linkedin":
                prompts = campaign.get("top_prompts") or []
                placeholder = any("a SaaS founder takeaway" in text for text, _count in prompts)
                match = not placeholder
                note = "Training user slot is the placeholder 'a SaaS founder takeaway' on the dominant rows." if placeholder else note
            if component == "style_examples":
                match = False
                note = "Training says 'Optional style example from a different post. Do not copy its sentences or its subject.' Inference says 'Style example from a different post. Do not copy it.'"
            if component == "dense_retrieval":
                match = False
                note = "Training puts a 'Retrieved note' in the user turn after a system caution. Inference puts 'Train-only retrieved note. Use it as evidence, not as wording to copy.' in the system turn, or the older 'Factual excerpts' block."
            if component == "persona_profile":
                match = False
                note = "Inference persona block begins 'Persona profile for Jason Lemkin.' That sentence is not the training guidance block."
            if component in {"graph_propositions", "distractors", "missing_information"}:
                match = False
            if component == "combined_context":
                match = False
                note = "Inference arm L joins guidance, style, dense, and a catalog note in one system message. Training rows that carry two markers are not that joined block."
            status = "unavailable" if not campaign.get("exists") else grade(component, count, share, match, dependence_share)
            if share is not None and share >= 0.8 and status == "E":
                note = (note + " " if note else "") + f"Among comparable rows, {identical}/{compared} have the same output as the context-free persona row."
            rows.append({
                "campaign": campaign["id"],
                "component": component,
                "status": status,
                "rows": count,
                "identical_share": "" if share is None else round(share, 4),
                "dependence_share": "" if dependence_share is None else round(dependence_share, 4),
                "note": note,
            })
    with (EXP / "TRAINING_INFERENCE_ALIGNMENT_MATRIX.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["campaign", "component", "status", "rows", "identical_share", "dependence_share", "note"])
        writer.writeheader()
        writer.writerows(rows)
    # Side-by-side for the coverage blog and X rows.
    if coverage and coverage.get("examples"):
        pieces = ["# Training and inference side by side", "", "Inference strings are the blocks used by EXP-20261203-001 `system_blocks`. Training strings are the stored rows.", ""]
        for label, key in (("complete_blog", "complete_blog"), ("context_free_x", "context_free_x"), ("medium_guidance", "medium_guidance"), ("dense_retrieval", "dense_retrieval")):
            example = coverage["examples"].get(key)
            if not example:
                continue
            medium = example.get("medium") or "blog"
            sides = inference_side(str(medium), example["user"], "", "")
            pieces.append(f"## {label}")
            pieces.append("")
            pieces.append("Training system:")
            pieces.append("")
            pieces.append(fence(clip(example.get("system") or "(no system message)")))
            pieces.append("")
            pieces.append("Training user:")
            pieces.append("")
            pieces.append(fence(clip(example.get("user") or "")))
            inference_key = {
                "complete_blog": "context_free",
                "context_free_x": "context_free",
                "medium_guidance": "medium_guidance",
                "dense_retrieval": "dense_retrieval",
            }[label]
            pieces.append("")
            pieces.append("Inference system for the corresponding arm:")
            pieces.append("")
            pieces.append(fence(clip(sides[inference_key]["system"] or "(no system message; chat template inserts the default Llama system block)")))
            pieces.append("")
            pieces.append("Inference user:")
            pieces.append("")
            pieces.append(fence(clip(sides[inference_key]["user"])))
            pieces.append("")
        if joint and joint.get("examples", {}).get("counterfactual"):
            example = joint["examples"]["counterfactual"]
            pieces.append("## counterfactual from the targeted joint file")
            pieces.append("")
            pieces.append("This row is in EXP-20261201-006. It is not in the coverage census unless that census counted it.")
            pieces.append("")
            pieces.append(fence(clip(example.get("system") or "")))
            pieces.append("")
            pieces.append(fence(clip(example.get("user") or "")))
            pieces.append("")
            pieces.append(fence(clip(example.get("output") or "", 800)))
            pieces.append("")
        (EXP / "TRAINING_INFERENCE_SIDE_BY_SIDE.md").write_text("\n".join(pieces), encoding="utf-8")


def main() -> None:
    hashes = {}
    for name, path in (("pass2", PASS2), ("dpo735", DPO735)):
        found = dir_hash(path) if path.is_dir() else ""
        hashes[name] = found
        hashes[name + "_ok"] = found == EXPECTED[name]
        print(json.dumps({"adapter": name, "match": hashes[name + "_ok"], "hash": found}), flush=True)
    campaigns = [summarize_campaign(*item) for item in CAMPAIGNS]
    dpo_reports = [summarize_dpo(item[0], item[1], item[2]) for item in HISTORICAL_DPO]
    dpo_reports.extend(summarize_dpo(item[0], item[2], item[4]) for item in CAMPAIGNS if item[3] == "dpo")
    packed = packed_coverage()
    print(json.dumps({"packed_rows": packed.get("rows"), "supervised": packed.get("supervised_tokens")}), flush=True)
    tokenizer = load_tokenizer()
    token_examples = {}
    for campaign in campaigns:
        for name, example in (campaign.get("examples") or {}).items():
            if not example.get("messages"):
                continue
            record_id = f"{campaign['id']}:{name}:{example['line']}"
            try:
                token_examples[record_id] = token_report(tokenizer, example["messages"], example.get("output") or "")
            except Exception as exc:  # noqa: BLE001
                token_examples[record_id] = {"error": str(exc)}
    write_reports(campaigns, dpo_reports, packed, hashes, token_examples)
    write_matrix(campaigns)
    (EXP / "metrics" / "source_hashes.json").write_text(
        json.dumps({item["id"]: item.get("sha256") for item in campaigns}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"wrote": str(EXP / "ACTUAL_TRAINING_INPUT_EXAMPLES.md"), "examples": len(token_examples)}), flush=True)


if __name__ == "__main__":
    main()
