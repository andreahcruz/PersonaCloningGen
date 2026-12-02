"""Create a candidate-only code/evidence handoff without copying model binaries.

The verified Chroma v2 package is inventoried by checksum but transferred
separately; its original Downloads directory is never modified.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tarfile

from backend.ontology import EXPECTED_SCREEN_DIGEST, EXPECTED_SCREEN_MODEL
from tools.verify_ontology_release import sha256, verify


ROOT = Path(__file__).resolve().parents[1]


def package(release: Path, chroma_package: Path, out: Path) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite a handoff bundle")
    verified = verify(release, chroma_package)
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=ROOT).returncode != 0:
        raise ValueError("Tracked code differs from HEAD; commit the tested code before packaging")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    contract = json.loads((release / "release-contract.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True)
    code = out / "ontology-code.tar.gz"
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(code), "HEAD"], cwd=ROOT, check=True)
    evidence = out / "ontology-release.tar.gz"
    with tarfile.open(evidence, "w:gz") as tar:
        for name in sorted(["release-contract.json", *contract["files"]]):
            tar.add(release / name, arcname=f"ontology-release/{name}", recursive=False)
    evaluation = out / "ontology-evaluation.tar.gz"
    evaluation_files = [
        ROOT / "artifacts/ontology-development-coverage-bound-20261202/questions.json",
        ROOT / "artifacts/ontology-gold-coverage-bound-20261202/questions.json",
        ROOT / "experiments/EXP-20261202-003-ontology-development-coverage/metrics/coverage.json",
        ROOT / "experiments/EXP-20261202-003-ontology-development-coverage/manifest.yaml",
        ROOT / "experiments/EXP-20261202-004-ontology-gold-coverage/metrics/coverage.json",
        ROOT / "experiments/EXP-20261202-004-ontology-gold-coverage/manifest.yaml",
        ROOT / "experiments/EXP-20261129-001-ontology-claim-extraction/sources.json",
    ]
    if not all(path.is_file() for path in evaluation_files):
        raise ValueError("Frozen evaluation dataset or coverage experiment is missing")
    with tarfile.open(evaluation, "w:gz") as tar:
        for path in evaluation_files:
            tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    development = json.loads(evaluation_files[0].read_text(encoding="utf-8"))["questions"]
    gold = json.loads(evaluation_files[1].read_text(encoding="utf-8"))["questions"]
    if len(development) != 24 or len(gold) != 30:
        raise ValueError("Frozen evaluation question counts changed")
    manifest = {
        "version": "ontology-aws-handoff.v1", "created_at": datetime.now(timezone.utc).isoformat(),
        "integration_commit": commit, "release_id": contract["release_id"],
        "release_contract_sha256": verified["release_contract_sha256"],
        "chroma_package_checksums_sha256": verified["package_checksums_sha256"],
        "chroma_collection": verified["collection"], "chroma_documents": verified["documents"],
        "chroma_dimensions": verified["dimensions"],
        "embedding": contract["chroma"], "writer": contract["writer"],
        "draft_screen": {"model": EXPECTED_SCREEN_MODEL, "digest": EXPECTED_SCREEN_DIGEST,
                         "scope": "automated_provisional_not_human_verified"},
        "artifacts": {code.name: sha256(code), evidence.name: sha256(evidence),
                      evaluation.name: sha256(evaluation)},
        "evaluation_sets": {"development_questions": len(development),
                            "development_ontology_supported": sum(q["ontology_coverage"] == "sufficient" for q in development),
                            "gold_questions": len(gold),
                            "gold_ontology_supported": sum(q["ontology_coverage"] == "sufficient" for q in gold),
                            "scope": "pre-generation retrieval status; no quality scores"},
        "chroma_transfer": "Transfer the separately verified snapshot directory intact; do not copy the legacy Chroma volume.",
        "aws_boundary": "Candidate only. No EC2 resource is created or modified by this package command.",
    }
    (out / "handoff-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "SHA256SUMS.txt").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in manifest["artifacts"].items()), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--chroma-package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.release, args.chroma_package, args.out), indent=2))
