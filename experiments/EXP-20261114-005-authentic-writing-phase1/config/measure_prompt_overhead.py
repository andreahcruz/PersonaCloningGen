"""Print metadata keys and a few prompt-overhead measurements. Read-only."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer
import yaml
from generate import summarize_persona, format_spec_to_prompt, build_prompt

TOKENIZER = ROOT / "host_finetune/output/lemkin_lora_relabel"
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
tokenizer.model_max_length = 10**9
analysis = json.loads((ROOT / "experiments/EXP-20261114-005-authentic-writing-phase1/metrics/length_analysis.json").read_text(encoding="utf-8"))
print("metadata")
for medium, info in analysis["metadata_inventory"].items():
    print(medium, "rows", info["rows"])
    for key, count in sorted(info["nonempty"].items()):
        print(" ", key, count)

profile = json.loads((ROOT / "data/persona_profile.json").read_text(encoding="utf-8"))
specs = yaml.safe_load((ROOT / "formats/format_specs.yaml").read_text(encoding="utf-8"))
summary = summarize_persona(profile)
print("persona_summary_tokens", len(tokenizer(summary, add_special_tokens=False)["input_ids"]))
print("persona_summary_chars", len(summary))
for name in ("blog_draft", "linkedin_post", "x_thread"):
    block = format_spec_to_prompt(specs[name])
    print(name, "format_tokens", len(tokenizer(block, add_special_tokens=False)["input_ids"]), "chars", len(block))
    prompt = build_prompt(specs[name], summary, "Can an 8-person startup sell to a CIO?", "B2B SaaS founders", "Teach one operator lesson", "none", "")
    print(" ", "deployed_prompt_tokens_no_rag", len(tokenizer(prompt, add_special_tokens=False)["input_ids"]), "chars", len(prompt))

# 5000-character retrieval block from the longest cleaned blog prefix
blog = json.loads(next(open(ROOT / "data/cleaned/jasonlemkin_blog.jsonl", encoding="utf-8")))
chunk = (blog.get("content") or "")[:5000]
print("rag_5000_chars_tokens", len(tokenizer(chunk, add_special_tokens=False)["input_ids"]), "actual_chars", len(chunk))
