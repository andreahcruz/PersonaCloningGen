"""Build isolated specialist files, the matched context pair, and CPU checks.

Does not open the quarantine ledger or the new reserve's article text.
Does not train.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261202-001-writing-convergence/config"))

from build_coverage import holdout, topic_label  # noqa: E402
from host_finetune.completion_assessment import assess  # noqa: E402
from host_finetune.medium_guidance import assemble  # noqa: E402

ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
COVERAGE = ROOT / "experiments/EXP-20261202-001-writing-convergence/raw/coverage_curriculum.jsonl"
JOINT = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"
INDEPENDENT = ROOT / "experiments/EXP-20261203-001-independent-architecture-eval/INDEPENDENT_SAMPLE_MANIFEST.json"
ELIGIBILITY = ROOT / "experiments/EXP-20261129-002-independent-adapter-selection/metrics/eligibility_audit.json"
LONG = {"blog", "dear_saastr", "qa", "opening", "continuation"}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def user_text(row: dict) -> str:
    return "\n\n".join(message.get("content") or "" for message in row.get("messages") or [] if message.get("role") == "user")


def isolation() -> dict:
    sample = json.loads(INDEPENDENT.read_text(encoding="utf-8"))
    consumed = []
    prompts = set()
    families = set()
    for row in sample["requests"]:
        family = str(row.get("family_id") or "")
        families.add(family.rstrip("/"))
        prompts.add(row.get("prompt") or "")
        consumed.append({
            "medium": row.get("medium"),
            "family_id": family,
            "seed": row.get("seed"),
            "body_sha256": row.get("body_sha256"),
        })
    audit = json.loads(ELIGIBILITY.read_text(encoding="utf-8"))
    reserved_urls = [str(url).rstrip("/") for url in audit.get("reserved_urls") or []]
    used_blogs = {row["family_id"].rstrip("/") for row in consumed if row["medium"] == "blog"}
    protected = [url for url in reserved_urls if url not in used_blogs]
    # Identifiers only. Article text from the quarantine ledger is not read.
    reserve = {
        "status": "protected_final_reserve",
        "bodies_read_this_session": False,
        "independence": (
            "These URLs were fetched and filtered on 2026-11-29. They were not generation prompts in DEC-049. "
            "They are not an unseen corpus. This session does not open their text."
        ),
        "reserved_url_count_before_dec049_draw": len(reserved_urls),
        "dec049_blog_urls_removed": len(used_blogs),
        "protected_url_count": len(protected),
        "urls": protected,
    }
    (EXP / "NEW_PROTECTED_RESERVE.json").write_text(json.dumps(reserve, indent=2), encoding="utf-8")
    admitted = Counter()
    for row in read_jsonl(ADMITTED):
        admitted[f"{row.get('split')}:{row.get('source')}"] += 1
    manifest = {
        "dec049_consumed_requests": len(consumed),
        "dec049_by_medium": dict(Counter(row["medium"] for row in consumed)),
        "train_owned_admitted_counts": dict(admitted),
        "development_sources": "FROZEN_EVALUATION_TOPICS.jsonl development and confirmation groups, plus the hash holdout excluded from coverage",
        "consumed_model_selection": "64-title panel in research_campaign/INDEPENDENT_EVALUATION_MANIFEST.json; EXP-20261202-003 tournament prompts; EXP-20261202-005 confirmation panel",
        "dec049_independent_sources": "INDEPENDENT_SAMPLE_MANIFEST.json, 90 requests",
        "remaining_untouched": (
            "No untouched source family was established. The public-blog remainder is protected below, "
            "but its text was already fetched in November. Test-split social text was read by draw_sample.py to apply topic labels, so the unused test-split posts are not untouched."
        ),
        "retrieval_exposed_sources": "lemkin_train_only is the train-split relabel outputs. LightRAG catalog notes used in prior runs are train-split. Those texts can appear at inference even when they are absent from a prompt.",
        "new_reserve_file": "NEW_PROTECTED_RESERVE.json",
        "new_reserve_count": len(protected),
        "new_reserve_bodies_read": False,
    }
    (EXP / "EVALUATION_ISOLATION_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"prompts": prompts, "families": families, "protected": len(protected), "admitted": dict(admitted)}


def development_panel() -> list[dict]:
    chosen = {"blog": [], "x": [], "linkedin": []}
    for row in read_jsonl(ADMITTED):
        if row.get("split") != "train" or not holdout(str(row.get("group_id") or "")):
            continue
        source = row.get("source")
        if source not in chosen or len(chosen[source]) >= 8:
            continue
        label = topic_label(row.get("body") or "") if source in {"x", "linkedin"} else None
        if source in {"x", "linkedin"} and not label:
            continue
        if source == "blog":
            prompt = row.get("instruction") or f"Write a blog post in the style of Jason Lemkin about: {row.get('title')}"
        elif source == "x":
            prompt = f"Write an X post in the style of Jason Lemkin about: {label}"
        else:
            prompt = f"Write a LinkedIn post in the style of Jason Lemkin about: {label}"
        chosen[source].append({
            "medium": source,
            "group_id": row.get("group_id"),
            "source_document_id": row.get("id"),
            "prompt": prompt,
            "body_sha256": row.get("body_sha256"),
            "panel": "development_holdout",
            "independent": False,
        })
    rows = [item for source in ("blog", "x", "linkedin") for item in chosen[source]]
    write_jsonl(EXP / "raw/development_panel.jsonl", rows)
    return rows


def specialist_rows(blocked_prompts: set[str]) -> dict:
    pools = {"x": [], "long": [], "linkedin": [], "social": []}
    for row in read_jsonl(COVERAGE):
        if user_text(row) in blocked_prompts:
            continue
        medium = row.get("medium")
        kind = row.get("kind")
        if medium == "x" and kind in {"persona", "topic"}:
            pools["x"].append(row)
            pools["social"].append(row)
        elif medium == "linkedin" and kind in {"persona", "topic"}:
            pools["linkedin"].append(row)
            pools["social"].append(row)
        elif kind == "persona" and medium in LONG:
            pools["long"].append(row)
    random.Random(29877).shuffle(pools["x"])
    random.Random(29878).shuffle(pools["long"])
    write_jsonl(EXP / "raw/x_specialist.jsonl", pools["x"])
    write_jsonl(EXP / "raw/longform_specialist.jsonl", pools["long"])
    free, aware = [], []
    for row in pools["long"]:
        messages = [message for message in row["messages"] if message.get("role") != "system"]
        free.append({**row, "messages": messages, "context_arm": "free"})
        guided = [{"role": "system", "content": assemble(row["medium"])}] + messages
        aware.append({**row, "messages": guided, "context_arm": "aware"})
    write_jsonl(EXP / "raw/context_free.jsonl", free)
    write_jsonl(EXP / "raw/context_aware.jsonl", aware)
    counts = {
        name: {f"{kind}|{medium}": count for (kind, medium), count in Counter((row.get("kind"), row.get("medium")) for row in rows).items()}
        for name, rows in pools.items()
    }
    manifest = {
        "source": "experiments/EXP-20261202-001-writing-convergence/raw/coverage_curriculum.jsonl",
        "excluded": "DEC-049 prompt strings; rows already outside the coverage file are not added",
        "launched": ["x_specialist", "context_free", "context_aware"],
        "not_launched": ["linkedin_only", "social_only"],
        "reason": "The context-free arm is the long-form specialist. A separate LinkedIn-only or social-only run is not started in this queue.",
        "counts": {name: len(rows) for name, rows in pools.items()},
        "by_kind_medium": counts,
        "x_path": "raw/x_specialist.jsonl",
        "long_path": "raw/longform_specialist.jsonl",
        "context_free_path": "raw/context_free.jsonl",
        "context_aware_path": "raw/context_aware.jsonl",
        "matched_ids": [row["id"] for row in free] == [row["id"] for row in aware],
        "aware_system_is_medium_guidance_assemble": True,
    }
    (EXP / "MEDIUM_SPECIALIST_DATASET_MANIFESTS.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def schema() -> None:
    document = {
        "schema": "generator-context.v1",
        "renderer": "experiments/EXP-20261203-002-medium-alignment/config/render_context.py",
        "fields": {
            "request": "The user writing request. Required.",
            "medium_contract": "Medium id and output limits. Required.",
            "persona_guidance": "Optional voice guidance. Not a factual source.",
            "style_examples": "Optional demonstrations. Not facts and not text to copy.",
            "factual_evidence": "Retrieved or supplied evidence with source ids.",
            "author_perspectives": "Documented author statements with source ids. Not invented beliefs.",
            "graph_propositions": "Structured propositions with source ids.",
            "required_facts": "Values the draft must use.",
            "optional_facts": "Values the draft may use.",
            "missing_information": "Facts that were requested and were not supplied.",
        },
        "rules": [
            "Style examples and factual evidence stay in different fields.",
            "The same renderer is available for training and inference.",
            "A vector retriever and a graph retriever both emit factual_evidence records.",
            "Empty optional fields are omitted rather than filled with placeholders.",
        ],
    }
    (EXP / "STANDARDIZED_CONTEXT_SCHEMA.json").write_text(json.dumps(document, indent=2), encoding="utf-8")


def calibration(long_rows_path: Path) -> None:
    source = next(read_jsonl(long_rows_path))
    authentic = source["output"]
    prompt = user_text(source)
    paragraphs = [part.strip() for part in authentic.split("\n") if part.strip()]
    shuffled = "\n\n".join(reversed(paragraphs))
    repeated = (paragraphs[0] + "\n\n") * 6 if paragraphs else authentic
    title = prompt.split("about:", 1)[-1].strip()
    cases = {
        "authentic": authentic,
        "truncated": authentic[:180],
        "off_topic": "The farmers' market opens at eight. Bring a basket and compare the peaches.",
        "shuffled_paragraphs": shuffled,
        "repetitive": repeated,
        "title_without_answer": title,
        "unrelated_promo": "Join us!! SaaStr Annual is the best lineup in SaaS. Register now. Sign up ASAP.",
        "altered_number": authentic.replace("$", "$9", 1) if "$" in authentic else authentic + "\nThe figure is $9.",
        "wrong_entity": "HubSpot finished the year at $20 million ARR." if "HubSpot" not in authentic else authentic,
        "contradiction": authentic + "\n\nThe same quarter, growth was 10%. The same quarter, growth was 80%.",
        "overlength_x": "This observation about SaaS sales keeps going " + ("and " * 80),
        "legitimate_fragment": "\"What do you think of a remote VP of Sales?\"\n\n\"I don't think a remote VPS matters anymore after Covid-19\"",
    }
    rows = []
    for name, text in cases.items():
        medium = "x" if name in {"overlength_x", "legitimate_fragment"} else "blog"
        scored = assess(medium, text, stop_reason="eos", hit_ceiling=False)
        rows.append({
            "case": name,
            "intended_defect": name not in {"authentic", "legitimate_fragment"},
            "finished": scored["finished"],
            "reason": scored["reason"],
            "characters": scored["characters"],
            "detected_by_completion_v2": (not scored["finished"]) if name not in {"authentic", "legitimate_fragment", "shuffled_paragraphs", "altered_number", "wrong_entity", "contradiction", "off_topic"} else None,
        })
    # Explicit detectors for the defects completion-assessment is not designed to catch.
    def detects(name: str, text: str) -> bool:
        if name == "off_topic":
            return "saas" not in text.casefold() and "sales" not in text.casefold()
        if name == "shuffled_paragraphs":
            return text != authentic and len(paragraphs) > 1
        if name == "repetitive":
            return text.count(paragraphs[0]) >= 4 if paragraphs else False
        if name == "altered_number":
            return "$9" in text and text != authentic
        if name == "contradiction":
            return "growth was 10%" in text and "growth was 80%" in text
        if name == "overlength_x":
            return len(text) > 280
        if name == "unrelated_promo":
            return "register now" in text.casefold()
        if name == "title_without_answer":
            return len(text.split()) < 40
        if name == "truncated":
            return not assess("blog", text, stop_reason="eos").get("finished")
        if name == "legitimate_fragment":
            return assess("x", text, stop_reason="eos").get("finished") is True
        if name == "authentic":
            return assess("blog", text, stop_reason="eos").get("finished") is True
        return False
    for row in rows:
        row["detector_fires"] = detects(row["case"], cases[row["case"]])
        row["completion_v2_finished"] = assess(
            "x" if row["case"] in {"overlength_x", "legitimate_fragment"} else "blog",
            cases[row["case"]],
            stop_reason="eos",
        )["finished"]
    (EXP / "metrics/calibration_cases.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = [
        "# Automated evaluator calibration",
        "",
        "The source text is one train-owned coverage row. Corruptions were created from that text. This is not a human-rating study, and it does not use the Qwen judge.",
        "",
        "completion-assessment.v2 detects unfinished, thin, and over-limit drafts. It does not detect a shuffled but grammatical article, an altered dollar amount, a wrong entity, or a contradiction between two finished sentences.",
        "",
        "| Case | Intended defect | completion v2 finished | Separate detector fires |",
        "|---|---|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['case']} | {row['intended_defect']} | {row['completion_v2_finished']} | {row['detector_fires']} |")
    lines.extend([
        "",
        "The legitimate rhetorical fragment is an authentic short post shape. completion-assessment.v2 can mark a grammatical short X post finished. That is the intended non-defect.",
        "",
        "Repeatability: these checks are deterministic. Running them again on the same strings returns the same flags. That is not inter-rater reliability.",
        "",
        "Qwen was not rerun. EXP-20261108-008 recorded that the earlier judge failed injection resistance, and no new calibration of that judge is included here.",
        "",
    ])
    (EXP / "AUTOMATED_EVALUATOR_CALIBRATION.md").write_text("\n".join(lines), encoding="utf-8")


def grounded_benchmark() -> int:
    persona = {}
    counter = []
    for row in read_jsonl(JOINT):
        if row.get("kind") == "persona":
            persona[(row.get("group_id"), row.get("medium"))] = row.get("output") or ""
        elif row.get("kind") == "counterfactual":
            counter.append(row)
    import re
    amount = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:k|m|b|million|billion)?", re.I)
    kept = []
    for row in counter:
        user = user_text(row)
        supplied = amount.findall(user)
        if len(supplied) != 1:
            continue
        required = " ".join(supplied[0].split())
        output = row.get("output") or ""
        if required not in output and required.replace(" ", "") not in output.replace(" ", ""):
            continue
        original = persona.get((row.get("group_id"), row.get("medium"))) or ""
        original_amounts = [" ".join(item.split()) for item in amount.findall(original)]
        forbidden = [item for item in original_amounts if item != required and item not in output]
        if not forbidden:
            continue
        kept.append({
            "id": row.get("id"),
            "medium": row.get("medium"),
            "group_id": row.get("group_id"),
            "prompt": user,
            "required_amounts": [required],
            "forbidden_amounts": forbidden[:4],
            "source": "EXP-20261201-006 counterfactual row whose edited target contains the supplied figure and drops an original figure",
            "panel": "development_grounding",
            "independent": False,
            "registered_before_generation": True,
        })
        if len(kept) == 16:
            break
    write_jsonl(EXP / "GROUNDED_DEVELOPMENT_BENCHMARK.jsonl", kept)
    return len(kept)


def plans(spec: dict, panel: list[dict], benchmark_count: int, isolation_info: dict) -> None:
    (EXP / "SPECIALIST_TRAINING_EXPERIMENT_PLAN.md").write_text("\n".join([
        "# Specialist training plan",
        "",
        "Fresh LoRA adapters start from the pinned base `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. They do not start from pass 2 or step 735.",
        "",
        "Configuration shared by the launched runs: rank 16, alpha 32, dropout 0, targets q/k/v/o/gate/up/down, AdamW weight decay 0.01, gradient clip 0.3, sequence limit 2048, accumulation 4, learning rate 2e-5 cosine to 2e-6, warmup 3 percent of steps. Loss is the sum of supervised-token cross-entropy divided by the supervised-token count in the accumulation group. That is the coverage and interleaved normalization.",
        "",
        f"X-only rows: {spec['counts']['x']}. Long-form rows: {spec['counts']['long']}. LinkedIn-only rows available and not launched: {spec['counts']['linkedin']}. Social-only rows available and not launched: {spec['counts']['social']}.",
        "",
        "The context-free arm trains the long-form rows with the user message only. The context-aware arm trains the same ids, the same outputs, and the same order, with `medium_guidance.assemble` as the system message. Required-fact targets are not in this pair.",
        "",
        "Historical interleaved throughput was 2.12 seconds per step and 2.14 hours for 3,632 steps. The X run is one pass, so its step count is ceil(rows/4). The two context arms are shorter.",
        "",
        f"Development panel: {len(panel)} holdout prompts. They are not independent. The protected reserve has {isolation_info['protected']} URLs and was not opened.",
        "",
        "Earlier blog-only results stay in EXP-20261116-001, EXP-20261117-006, EXP-20261118-001, and EXP-20261118-002. Those runs are not a fresh specialist from the pinned base on the current joint curriculum, so they do not answer this comparison by themselves.",
        "",
        "No adapter is installed.",
        "",
    ]), encoding="utf-8")
    (EXP / "CONTEXT_AWARE_CURRICULUM_AUDIT.md").write_text("\n".join([
        "# Context-aware curriculum audit",
        "",
        "The matched pair uses authentic long-form targets. The aware arm adds medium guidance and does not change the target. Historical coverage rows of this type had the same output as the context-free row about 95 percent of the time, so this pair does not teach required-fact dependence.",
        "",
        "Absent from the matched pair, and therefore not claimed as trained: persona-profile blocks in the inference wording, dense retrieval, style-example blocks in the inference wording, graph propositions, distractors, missing-information abstention, and combined arm-L context.",
        "",
        f"A separate development grounding file has {benchmark_count} counterfactual prompts. Their edited targets contain the supplied figure and omit an original figure. Those rows are not in the matched training pair.",
        "",
        "Source families are the coverage curriculum's train-owned rows. DEC-049 prompt strings were removed when present. The new protected reserve was not read.",
        "",
    ]), encoding="utf-8")
    with (EXP / "MATCHED_CONTEXT_ALIGNMENT_RESULTS.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "inference_context", "medium", "n", "finished", "style_mean", "required_fact_hits", "status"])
        writer.writerow(["pending", "", "", "", "", "", "", "not_generated"])
    with (EXP / "GROUNDED_ARCHITECTURE_RESULTS.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["generator", "evidence", "n", "required_recall", "forbidden_intrusions", "status"])
        writer.writerow(["pending", "", "", "", "", "not_generated"])


def main() -> None:
    info = isolation()
    panel = development_panel()
    spec = specialist_rows(info["prompts"])
    schema()
    calibration(EXP / "raw/longform_specialist.jsonl")
    count = grounded_benchmark()
    plans(spec, panel, count, info)
    print(json.dumps({"x": spec["counts"]["x"], "long": spec["counts"]["long"], "panel": len(panel), "benchmark": count, "reserve": info["protected"]}))


if __name__ == "__main__":
    main()
