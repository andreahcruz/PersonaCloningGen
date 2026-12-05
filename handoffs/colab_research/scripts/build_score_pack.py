"""Build a private zip the teammate can unzip at the clone root.

The zip is written under local_bundles, which Git ignores. It does not
include checkpoint weights or the 32-topic test.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEST_DIR = REPO / "handoffs" / "colab_research" / "local_bundles"
ZIP_PATH = DEST_DIR / "teammate_score_pack.zip"

FILES = [
    "host_finetune/__init__.py",
    "host_finetune/persona_evaluator.py",
    "host_finetune/persona_evaluator.json",
    "host_finetune/claim_judge.py",
    "host_finetune/unified_eval.py",
    "host_finetune/voice_distance.py",
    "host_finetune/writing_quality.py",
    "host_finetune/train_only_index.py",
    "host_finetune/split_groups.py",
    "host_finetune/eval_gold_rag.py",
    "host_finetune/relabel_continuations.py",
    "host_finetune/sft_chunk_utils.py",
    "host_finetune/exemplars/fixed_style_candidates.json",
    "eval_tools/__init__.py",
    "eval_tools/bootstrap_ci.py",
    "eval_tools/voice_fixed.py",
    "eval_tools/length_control.py",
    "formats/format_specs.yaml",
    "data/openai_ft/lemkin_gold_eval.jsonl",
    "experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl",
    "experiments/EXP-20261121-007-length-coherence/FROZEN_DIAGNOSTIC_PANEL.jsonl",
    "experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl",
    "experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl",
    "experiments/EXP-20261003-003-complete-source-sft-v3/raw/dispositions.jsonl",
    "experiments/EXP-20261122-006-apr-pilot/config/apr_prompt.py",
    "docs/research/papers/[005] Li 2025 - Beyond Profile Deep Persona Simulation.pdf",
    "docs/research/papers/[046] Wu 2025 - Long Text Style Transfer Dual-Layered.pdf",
    "docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf",
    "research_campaign/papers/rags-to-style-2024.personalize-1.11.pdf",
    "research_campaign/papers/wegmann-2022.repl4nlp-1.26.pdf",
    "research_campaign/papers/eliciting-2606.05716.pdf",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


README = """# Teammate score pack

Unzip this archive at the root of the repository clone, so `host_finetune/`
lands next to `AGENTS.md`. Then:

```text
python -c "from host_finetune.persona_evaluator import policy; print(policy()['active_profile'])"
```

The expected profile is `october-2026.v1`. Install PyYAML if that import asks for `yaml`.

`persona_evaluator.py` is not on GitHub because it is untracked on `codex/ft-mtask-01`. The same is true of the 12-title panel and `included_train.jsonl`. This archive does not push the branch.

## What is here

- The October scorer and the modules it imports.
- Reference tables the style distance reads: the relabel `dataset.jsonl`, its split assignments, and `dispositions.jsonl`.
- `included_train.jsonl`: 1,829 train-owned blog ids and titles. Article bodies are in the tracked file `data/cleaned/jasonlemkin_blog.jsonl`.
- `FROZEN_DIAGNOSTIC_PANEL.jsonl`: the 12 validation titles from `EXP-20261121-007`. Seeds 260 and 261. This is the development panel.
- Papers for APR, ZeroStylus, RAGs to Style, Wegmann, Chen, and style-eliciting prompts.

## What is not here

- Checkpoint-250 weights. Those are the separate adapter bundle.
- The 32-topic test. Leave it closed.
- A LOGIC paper or a PerFine paper. Neither is in the local library.
- Chen's Figure 1, Table IV, and appendix strings. The included PDF is arXiv v1, and those strings are absent from it. Having the PDF does not unblock that experiment.
- The style-eliciting decoder and its 1,010-feature inventory.

Do not post this zip publicly. It contains author-written reference text.
"""


def main() -> None:
    missing = [relative for relative in FILES if not (REPO / relative).is_file()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README_SCORE_PACK.md", README)
        for relative in FILES:
            path = REPO / relative
            digest = sha256_file(path)
            archive.write(path, relative)
            manifest.append({"path": relative, "bytes": path.stat().st_size, "sha256": digest})
        archive.writestr("SHA256SUMS.json", json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"zip": str(ZIP_PATH), "bytes": ZIP_PATH.stat().st_size, "files": len(FILES)}))


if __name__ == "__main__":
    main()
