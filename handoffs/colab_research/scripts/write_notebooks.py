"""Write the thin Colab notebooks. Re-runnable."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"

METHODS = [
    "M-APR",
    "M-ZEROSTYLUS",
    "M-PERSONARAG",
    "M-RAGS-STYLE",
    "M-LIGHTRAG",
    "M-ONTOLOGY",
    "M-CHEN-PROMPT",
    "M-ELICIT",
    "M-LOGIC",
    "M-PERFINE",
]


def notebook(title: str, markdown: str, code: str) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": _lines(markdown)},
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": _lines(code),
            },
        ],
    }


def _lines(text: str) -> list[str]:
    rows = text.splitlines(keepends=True)
    if rows and not rows[-1].endswith("\n"):
        rows[-1] += "\n"
    return rows


def main() -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    specs = {
        "00_setup.ipynb": notebook(
            "Setup",
            "# Setup\n\nInstall the Colab packages, find the repository, and verify the October evaluator plus the checkpoint-250 checksum. This cell does not download Llama weights.",
            """from pathlib import Path
import sys
ROOT = Path.cwd().resolve()
while not (ROOT / "AGENTS.md").is_file() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "handoffs" / "colab_research"))
from shared.artifacts import checkpoint_dir, ADAPTER_SHA256
from shared.evaluation import policy_summary
print(policy_summary()["active_profile"])
print(checkpoint_dir())
print(ADAPTER_SHA256)
""",
        ),
        "01_load_checkpoint250.ipynb": notebook(
            "Load",
            "# Load checkpoint 250\n\nPrepares a portable adapter copy. The weight load runs only when CUDA is available. A CPU session records UNVERIFIED and does not claim a generation test.",
            """from pathlib import Path
import sys
ROOT = Path.cwd().resolve()
while not (ROOT / "AGENTS.md").is_file() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "handoffs" / "colab_research"))
from shared.generation import load_checkpoint_250, prepare_portable_adapter
from shared.persistence import output_dir
import torch
work = output_dir("checkpoint-250-load")
adapter = prepare_portable_adapter(work / "adapter")
print({"adapter_copy": str(adapter), "cuda": torch.cuda.is_available()})
if torch.cuda.is_available():
    model, tokenizer, note = load_checkpoint_250(work)
    print(note)
else:
    print({"gpu_inference": "UNVERIFIED", "reason": "CUDA is not available in this session"})
""",
        ),
        "02_retrieval_eval_smoke.ipynb": notebook(
            "Retrieval smoke",
            "# Retrieval and evaluation smoke\n\nRanks three synthetic sentences and prints the October policy name. This is not a research retrieval method.",
            """from pathlib import Path
import sys
ROOT = Path.cwd().resolve()
while not (ROOT / "AGENTS.md").is_file() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "handoffs" / "colab_research"))
from shared.evaluation import policy_summary
from shared.retrieval_smoke import rank_synthetic
print(policy_summary()["active_profile"])
print(rank_synthetic("pricing contracts", [
    {"id": "keep", "text": "pricing contracts for a startup"},
    {"id": "drop", "text": "a note about the weather"},
]))
""",
        ),
    }
    for index, method_id in enumerate(METHODS, start=10):
        specs[f"{index:02d}_{method_id}.ipynb"] = notebook(
            method_id,
            f"# {method_id}\n\nRead `experiments/{method_id}.md` before changing this notebook. The cell records a smoke status. It does not train and it does not open the 32-topic test.",
            f"""from pathlib import Path
import sys
ROOT = Path.cwd().resolve()
while not (ROOT / "AGENTS.md").is_file() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "handoffs" / "colab_research"))
from shared.methods import smoke
record = smoke("{method_id}")
print(record["status"])
print(record["errors"])
""",
        )
    for name, payload in specs.items():
        (NOTEBOOKS / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(len(specs))


if __name__ == "__main__":
    main()
