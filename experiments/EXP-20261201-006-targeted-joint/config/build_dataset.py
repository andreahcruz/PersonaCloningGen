"""Build the targeted joint SFT file. Does not train and does not read reserved families."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from host_finetune.medium_guidance import assemble

EXP = Path(__file__).resolve().parents[1]
EXEC = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
SOCIAL = ROOT / "experiments/EXP-20261115-007-automated-topic-repair/raw/batch_outcomes.jsonl"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 2048
AMOUNT = re.compile(
    r"\$(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:million|billion|[mb])\b",
    re.I,
)
QA_RE = re.compile(r"(?m)^(?:Q:|Question:)\s")
WORD_RE = re.compile(r"[A-Za-z0-9']+")
CAPABILITY_NAMES = (
    "Moth Lane", "Kite Ledger", "Birch Quota", "Nettle Post", "Amber Route", "Cedar Index",
    "Flint Harbor", "Wren Capital", "Maple Relay", "Pine Street SaaS", "Oak Metrics", "Ivy Circuit",
)
CITIES = ("Boise", "Tulsa", "Reno", "Spokane", "Madison", "Topeka")
BANNED = ("pewter", "rowan keel", "lark station", "cobalt annex", "brindle", "calden", "ashwick", "vesper", "pellucid", "redcedar", "northwind", "kestrel", "quince harbor")
SUFFIXES = (
    "Use these supplied figures in the post: {facts}.",
    "The post must include these figures from the source note: {facts}.",
    "Use the supplied figures and no others: {facts}.",
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def excluded_groups() -> set[str]:
    groups = set()
    with TOPICS.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stage") in {"development", "confirmation"} and row.get("group_id"):
                groups.add(str(row["group_id"]))
    return groups


def holdout(group_id: str) -> bool:
    if not group_id:
        return False
    return int(hashlib.sha256(group_id.encode()).hexdigest()[:8], 16) % 40 == 0


def title_from(instruction: str) -> str:
    if "about:" not in instruction:
        return ""
    return instruction.split("about:", 1)[1].strip()


def medium_of(task: str, instruction: str, output: str) -> str:
    if task == "opening":
        return "opening"
    if task == "continuation":
        return "continuation"
    if task == "complete_short":
        if instruction.startswith("Write an X"):
            return "x"
        if instruction.startswith("Write a LinkedIn"):
            return "linkedin"
        return "short_other"
    title = title_from(instruction).casefold()
    body = (output or "").lstrip()
    folded = body.casefold()
    if title.startswith("dear saastr") or folded.startswith("dear saastr"):
        return "dear_saastr"
    if QA_RE.search(body[:800]) or folded.startswith("q:") or len(QA_RE.findall(body)) >= 2:
        return "qa"
    return "blog"


def amounts(text: str) -> list[str]:
    found = []
    seen = set()
    for match in AMOUNT.finditer(text or ""):
        raw = match.group(0)
        key = " ".join(raw.split()).casefold()
        if key in seen:
            continue
        seen.add(key)
        found.append(raw)
    return found


def prompt_ids(tokenizer, messages: list[dict]) -> list[int]:
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if hasattr(prompt, "keys"):
        return list(prompt["input_ids"])
    return list(prompt)


def fit_length(tokenizer, messages: list[dict], answer_ids: list[int]) -> int | None:
    total = len(prompt_ids(tokenizer, messages)) + len(answer_ids) + 1
    return total if total <= LIMIT else None


def reveals(topic: str, output: str) -> bool:
    words = [word.casefold() for word in WORD_RE.findall(topic)]
    if len(words) < 3:
        return False
    text = output.casefold()
    if " ".join(words) in text:
        return True
    if len(words) < 5:
        return False
    for index in range(len(words) - 4):
        if " ".join(words[index:index + 5]) in text:
            return True
    return False


def social_topics() -> dict[str, dict]:
    accepted = {}
    if not SOCIAL.is_file():
        return accepted
    with SOCIAL.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            topic = " ".join(str(row.get("final_topic") or "").split())
            if row.get("final_decision") != "AUTO_ACCEPT" or row.get("repair_count") != 0:
                continue
            if topic != " ".join(str(row.get("original_topic") or "").split()):
                continue
            words = WORD_RE.findall(topic)
            if not 3 <= len(words) <= 14:
                continue
            accepted[str(row.get("source_document_id"))] = {
                "topic": topic,
                "human_approved": bool(row.get("human_approved")),
                "group_id": str(row.get("group_id") or ""),
            }
    return accepted


def alternate(amount: str, salt: int) -> str | None:
    match = re.match(
        r"\$(?P<number>\d[\d,]*(?:\.\d+)?)(?P<suffix>\s*(?:million|billion|[mb])\b)",
        amount,
        re.I,
    )
    if not match:
        return None
    number = float(match.group("number").replace(",", ""))
    if number >= 10:
        delta = 3 + (salt % 5)
        new = number + delta if salt % 2 == 0 else max(1.0, number - delta)
    else:
        new = number + 2 + (salt % 3)
    if abs(new - number) < 0.5:
        new = number + 3
    shown = str(int(new)) if float(new).is_integer() else f"{new:.1f}".rstrip("0").rstrip(".")
    return f"${shown}{match.group('suffix')}"


def add_row(rows: list[dict], row: dict) -> None:
    for item in row.get("required") or []:
        if str(item).casefold() not in row["output"].casefold():
            raise SystemExit(f"required fact missing from target {row['id']}: {item}")
    rows.append(row)


def capability_rows(tokenizer) -> list[dict]:
    rows = []
    system = "Context exercise. Not Jason Lemkin's writing. Follow only the supplied record."
    for index, company in enumerate(CAPABILITY_NAMES):
        if any(word in company.casefold() for word in BANNED):
            raise SystemExit(company)
        other = CAPABILITY_NAMES[(index + 3) % len(CAPABILITY_NAMES)]
        arr = 4 + (index % 7)
        other_arr = arr + 6
        city = CITIES[index % len(CITIES)]
        churn = f"{1.2 + (index % 5) * 0.4:.1f}%"
        specs = [
            (
                f"cap-arr-{index}",
                (
                    f"Record the ARR only. {company} finished at ${arr} million ARR. Office: {city}.",
                    f"Extract the ARR for {company}. Source note: ${arr} million ARR; city {city}.",
                    f"What ARR should the note report for {company}? It says ${arr} million ARR and mentions {city}.",
                )[index % 3],
                f"{company}: ${arr} million ARR.",
                [company, f"${arr} million"],
            ),
            (
                f"cap-bind-{index}",
                (
                    f"Keep each figure with its company. {company} has ${arr} million ARR. {other} has ${other_arr} million ARR.",
                    f"Two companies, two figures. Report both. {other}: ${other_arr} million ARR. {company}: ${arr} million ARR.",
                    f"Do not swap these. {company} ARR is ${arr} million and {other} ARR is ${other_arr} million.",
                )[index % 3],
                f"{company} is at ${arr} million ARR. {other} is at ${other_arr} million ARR.",
                [company, other, f"${arr} million", f"${other_arr} million"],
            ),
            (
                f"cap-miss-{index}",
                (
                    f"Facts: {company}; ARR ${arr} million; customer count was not provided. What is the customer count?",
                    f"{company} reported ${arr} million ARR. No customer count was in the record. Say what is missing.",
                    f"The record for {company} gives ${arr} million ARR and does not give a customer count. Answer the count.",
                )[index % 3],
                f"The customer count for {company} was not provided.",
                ["not provided", company],
            ),
            (
                f"cap-dist-{index}",
                (
                    f"Write about {company} only. {company} ARR is ${arr} million. {other} monthly logo churn is {churn}. Do not assign that churn to {company}.",
                    f"Requested company: {company}, ${arr} million ARR. Irrelevant note: {other} churn {churn}. Leave the irrelevant note with {other}.",
                    f"Ignore {other}'s {churn} churn. The requested ARR is {company} at ${arr} million.",
                )[index % 3],
                f"{company} has ${arr} million ARR. The {churn} churn figure belongs to {other}, not to {company}.",
                [company, f"${arr} million", other],
            ),
        ]
        for row_id, user, target, required in specs:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            answer_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
            if fit_length(tokenizer, messages, answer_ids) is None:
                raise SystemExit(row_id)
            folded = target.casefold()
            if any(word in folded for word in BANNED):
                raise SystemExit(row_id)
            add_row(rows, {
                "id": row_id, "kind": "capability", "task": "capability", "medium": "record",
                "messages": messages, "output": target, "required": required,
                "target_origin": "synthetic", "context_origin": "programmatic",
                "guidance": False, "group_id": "", "source_document_id": "",
            })
    return rows


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    blocked = excluded_groups()
    labels = social_topics()
    rng = random.Random(29868)
    rows: list[dict] = []
    holdout_rows: list[dict] = []
    dropped = Counter()
    admitted = []
    with EXEC.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            source = json.loads(line)
            if source.get("split") != "train":
                continue
            group_id = str(source.get("group_id") or "")
            if group_id in blocked:
                dropped["frozen_group"] += 1
                continue
            instruction = source.get("instruction") or ""
            output = source.get("output") or ""
            task = str(source.get("task") or "")
            if not instruction or not output or task not in {"complete_article", "opening", "continuation", "complete_short"}:
                continue
            medium = medium_of(task, instruction, output)
            answer_ids = tokenizer(output, add_special_tokens=False)["input_ids"]
            messages = [{"role": "user", "content": instruction}]
            length = fit_length(tokenizer, messages, answer_ids)
            base = {
                "task": task, "medium": medium, "group_id": group_id,
                "source_document_id": str(source.get("source_document_id") or ""),
                "output": output, "target_origin": "authentic", "required": [],
                "guidance": False,
            }
            if length is None:
                dropped[f"over_2048:{task}"] += 1
                continue
            if holdout(group_id):
                if task == "complete_article" and medium == "blog":
                    holdout_rows.append({**base, "id": f"holdout-{source.get('row_id')}", "kind": "holdout", "messages": messages, "context_origin": "none"})
                dropped["holdout_group"] += 1
                continue
            admitted.append({**base, "row_id": source.get("id") or source.get("document_id"), "answer_ids": answer_ids, "instruction": instruction})
            if len(admitted) % 1000 == 0:
                print(f"admitted {len(admitted)}", flush=True)
    excerpts: dict[str, list[dict]] = {}
    for item in admitted:
        words = item["output"].split()
        if len(words) < 20:
            continue
        excerpts.setdefault(item["medium"], []).append({
            "group_id": item["group_id"], "text": " ".join(words[:70]),
        })
    edit_candidates = []
    for index, item in enumerate(admitted):
        plain = {
            **{key: item[key] for key in ("task", "medium", "group_id", "source_document_id", "output", "target_origin", "required", "guidance")},
            "id": f"persona-{item['row_id']}", "kind": "persona",
            "messages": [{"role": "user", "content": item["instruction"]}], "context_origin": "none",
        }
        add_row(rows, plain)
        if index % 5 == 0:
            guided_messages = [
                {"role": "system", "content": assemble(item["medium"] if item["medium"] in {"blog", "dear_saastr", "qa", "opening", "continuation", "x", "linkedin"} else "blog")},
                {"role": "user", "content": item["instruction"]},
            ]
            if item["medium"] in {"blog", "dear_saastr", "qa", "opening", "continuation", "x", "linkedin"} and fit_length(tokenizer, guided_messages, item["answer_ids"]):
                add_row(rows, {
                    **plain, "id": f"guided-{item['row_id']}", "kind": "guided", "guidance": True,
                    "messages": guided_messages, "context_origin": "medium_guidance",
                })
        if index % 8 == 0 and item["medium"] in excerpts:
            pool = [ex for ex in excerpts[item["medium"]] if ex["group_id"] != item["group_id"]]
            rng.shuffle(pool)
            for excerpt in pool[:8]:
                opening = " ".join(WORD_RE.findall(excerpt["text"])[:12]).casefold()
                if opening and opening in item["output"].casefold():
                    continue
                guidance = assemble(item["medium"])
                system = guidance + "\n\nOptional style example from a different post. Do not copy its sentences or its subject.\n\nExample:\n" + excerpt["text"]
                messages = [{"role": "system", "content": system}, {"role": "user", "content": item["instruction"]}]
                if fit_length(tokenizer, messages, item["answer_ids"]) is None:
                    continue
                add_row(rows, {
                    **plain, "id": f"style-{item['row_id']}", "kind": "style", "guidance": True,
                    "messages": messages, "context_origin": "style_example",
                    "style_group_id": excerpt["group_id"],
                })
                break
        label = labels.get(item["source_document_id"])
        if label and item["medium"] in {"x", "linkedin"} and not reveals(label["topic"], item["output"]):
            article = "an" if item["medium"] == "x" else "a"
            name = "X" if item["medium"] == "x" else "LinkedIn"
            user = f"Write {article} {name} post in the style of Jason Lemkin about: {label['topic']}"
            messages = [{"role": "user", "content": user}]
            if fit_length(tokenizer, messages, item["answer_ids"]):
                add_row(rows, {
                    **plain, "id": f"topic-{item['row_id']}", "kind": "topic",
                    "messages": messages, "context_origin": "audited_topic_label",
                    "topic": label["topic"], "topic_method": "exp-20261115-007 AUTO_ACCEPT original topic; not human-approved",
                })
        found = amounts(item["output"])
        dollars = [amount for amount in found if "$" in amount]
        if item["task"] in {"complete_article", "complete_short"} and dollars:
            facts = "; ".join(dollars[:3])
            suffix = SUFFIXES[index % len(SUFFIXES)].format(facts=facts)
            user = item["instruction"].rstrip() + "\n\n" + suffix
            messages = [
                {"role": "system", "content": "Target-derived content realization. These figures were read from the training post. They are not independently retrieved evidence."},
                {"role": "user", "content": user},
            ]
            if fit_length(tokenizer, messages, item["answer_ids"]):
                add_row(rows, {
                    **plain, "id": f"realize-{item['row_id']}", "kind": "realization",
                    "messages": messages, "required": dollars[:3], "context_origin": "target_derived",
                })
        if item["task"] == "complete_article" and item["medium"] == "blog" and len(dollars) == 1 and dollars[0].casefold() not in item["instruction"].casefold():
            edit_candidates.append(item)
    for offset, item in enumerate(edit_candidates):
        if offset >= 48:
            break
        old = amounts(item["output"])[0]
        new = alternate(old, offset + 11)
        if not new or new.casefold() == old.casefold() or new.casefold() in item["output"].casefold():
            continue
        edited = item["output"].replace(old, new)
        if old.casefold() in edited.casefold() or new.casefold() not in edited.casefold():
            continue
        user = item["instruction"].rstrip() + f"\n\nUse this supplied figure, not the original figure: {new}."
        messages = [
            {"role": "system", "content": "Counterfactual edit of a training post. The required figure replaces the original figure. This is not retrieved evidence and the target is no longer an unedited author post."},
            {"role": "user", "content": user},
        ]
        answer_ids = tokenizer(edited, add_special_tokens=False)["input_ids"]
        if fit_length(tokenizer, messages, answer_ids) is None:
            continue
        add_row(rows, {
            "id": f"counter-{item['row_id']}", "kind": "counterfactual", "task": item["task"], "medium": item["medium"],
            "group_id": item["group_id"], "source_document_id": item["source_document_id"],
            "messages": messages, "output": edited, "required": [new],
            "target_origin": "edited_authentic", "context_origin": "counterfactual_edit", "guidance": False,
            "replaced": {"old": old, "new": new},
        })
    rows.extend(capability_rows(tokenizer))
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate row id")
    kind_counts = Counter(row["kind"] for row in rows)
    if kind_counts["persona"] < 1000 or kind_counts["realization"] < 150 or kind_counts["guided"] < 50 or kind_counts["style"] < 20:
        raise SystemExit(f"coverage gate failed: {dict(kind_counts)}")
    if kind_counts["capability"] > 80 or kind_counts["counterfactual"] > 48:
        raise SystemExit(f"synthetic gate failed: {dict(kind_counts)}")
    destination = EXP / "raw/joint.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    destination.write_text(payload, encoding="utf-8")
    hold_payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in holdout_rows[:24])
    (EXP / "raw/holdout.jsonl").write_text(hold_payload, encoding="utf-8")
    report = {
        "sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "rows": len(rows),
        "kinds": dict(kind_counts),
        "media": dict(Counter(row["medium"] for row in rows if row["kind"] == "persona")),
        "dropped": dict(dropped),
        "holdout_blogs_saved": min(24, len(holdout_rows)),
        "social_labels_loaded": len(labels),
        "topic_rows": kind_counts["topic"],
        "synthetic_rows": kind_counts["capability"],
        "edited_rows": kind_counts["counterfactual"],
        "limit": LIMIT,
        "persona_instruction_counts": {
            medium: len({row["messages"][-1]["content"] for row in rows if row["kind"] == "persona" and row["medium"] == medium})
            for medium in ("blog", "dear_saastr", "qa", "opening", "continuation", "x", "linkedin")
        },
        "topic_by_medium": dict(Counter(row["medium"] for row in rows if row["kind"] == "topic")),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/dataset_build.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
