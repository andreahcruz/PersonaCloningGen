"""CPU checks for the Colab handoff. This does not load checkpoint 250."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.artifacts import (  # noqa: E402
    ADAPTER_SHA256,
    checkpoint_dir,
    load_manifest,
    verify_sha256,
)
from shared.evaluation import policy_summary  # noqa: E402
from shared.methods import PAPERS, smoke  # noqa: E402
from shared.reporting import REQUIRED_FIELDS  # noqa: E402
from shared.retrieval_smoke import rank_synthetic  # noqa: E402

SECRET_MARKERS = ("hf_", "ghp_", "github_pat_", "AKIA", "BEGIN PRIVATE KEY", "AIza")
REQUIRED_DOCS = (
    "README.md",
    "START_HERE.md",
    "PROJECT_CONTEXT.md",
    "BASELINE_MODELS.md",
    "DATASETS_AND_SPLITS.md",
    "EVALUATION_PROTOCOL.md",
    "EXPERIMENT_ASSIGNMENTS.md",
    "EXPERIMENT_STATUS.md",
    "METHOD_FIDELITY.md",
    "COLAB_SETUP.md",
    "TROUBLESHOOTING.md",
    "AUDIT.md",
    "ARTIFACT_MANIFEST.json",
    "requirements-colab.txt",
)


def main() -> None:
    failures: list[str] = []
    for name in REQUIRED_DOCS:
        if not (ROOT / name).is_file():
            failures.append(f"missing {name}")
    for method_id in PAPERS:
        config = ROOT / "configs" / "methods" / f"{method_id}.json"
        document = ROOT / "experiments" / f"{method_id}.md"
        notebook = next(ROOT.joinpath("notebooks").glob(f"*_{method_id}.ipynb"), None)
        if not config.is_file():
            failures.append(f"missing config {method_id}")
        if not document.is_file():
            failures.append(f"missing experiment doc {method_id}")
        if notebook is None:
            failures.append(f"missing notebook {method_id}")
        else:
            _parse_notebook(notebook, failures)
    for notebook in (ROOT / "notebooks").glob("*.ipynb"):
        _parse_notebook(notebook, failures)
        text = notebook.read_text(encoding="utf-8")
        if "C:\\\\Users" in text or "C:/Users" in text:
            failures.append(f"notebook contains a workstation path: {notebook.name}")
    manifest = load_manifest()
    for item in manifest["artifacts"]:
        if item.get("distribution") == "missing":
            continue
        path = REPO / item["repo_path"]
        if item["kind"] == "file":
            if not path.is_file():
                failures.append(f"manifest file missing: {item['repo_path']}")
                continue
            if item.get("sha256"):
                try:
                    verify_sha256(path, item["sha256"])
                except ValueError as exc:
                    failures.append(str(exc))
        elif item["kind"] == "directory" and not path.is_dir():
            failures.append(f"manifest directory missing: {item['repo_path']}")
    try:
        checkpoint_dir()
    except (FileNotFoundError, ValueError) as exc:
        failures.append(str(exc))
    summary = policy_summary()
    if summary["active_profile"] != "october-2026.v1":
        failures.append("evaluator profile changed")
    ranked = rank_synthetic(
        "startup pricing",
        [
            {"id": "a", "text": "startup pricing and contracts"},
            {"id": "b", "text": "a recipe for bread"},
        ],
    )
    if ranked[0]["id"] != "a":
        failures.append("synthetic retrieval smoke failed")
    sample = smoke("M-APR")
    if any(field not in sample for field in REQUIRED_FIELDS):
        failures.append("smoke record dropped a required field")
    if sample["aggregate_metrics"] is not None:
        failures.append("smoke wrote a metric")
    scan_roots = [ROOT / "shared", ROOT / "scripts", ROOT / "notebooks", ROOT / "configs"]
    for folder in scan_roots:
        for path in folder.rglob("*"):
            if path.name == "verify_package.py":
                continue
            if not path.is_file() or path.suffix not in {".py", ".ipynb", ".json", ".txt", ".md"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for marker in SECRET_MARKERS:
                if marker in text:
                    failures.append(f"possible secret marker {marker} in {path}")
    if failures:
        print(json.dumps({"status": "FAIL", "failures": failures}, indent=2))
        raise SystemExit(1)
    print(json.dumps({"status": "PASS", "adapter_sha256": ADAPTER_SHA256, "profile": summary["active_profile"]}))


def _parse_notebook(path: Path, failures: list[str]) -> None:
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        failures.append(f"{path.name} is not JSON: {exc}")
        return
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        try:
            ast.parse(source)
        except SyntaxError as exc:
            failures.append(f"{path.name} syntax error: {exc}")


if __name__ == "__main__":
    main()
