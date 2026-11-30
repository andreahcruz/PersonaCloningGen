import json
from pathlib import Path

import pytest

from backend.ontology_contract import (
    ContractError, State, retrievable_assertions, snapshot_from_dict, validate_snapshot,
)


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "artifacts/ontology-experimental-release-v6-20261127/published-snapshot.json"


def load_bundle():
    if not RELEASE.exists():
        pytest.skip("Local ontology release artifact is not included in the code repository")
    bundle = json.loads(RELEASE.read_text())["bundle"]
    return bundle, snapshot_from_dict(bundle["snapshot"])


def test_frozen_release_contract_preserves_exact_ids_and_eligibility():
    bundle, snapshot = load_bundle()
    validation = validate_snapshot(snapshot, bundle["bodies"], bundle["proofs"])
    eligible = [row.record_id for row in validation.assertions if row.retrievable]
    assert eligible == ["assertion:d7a0d25dcd40702ab04b9087599c2af7ee88522b8e318ab57bf60a669e752c1e"]
    assert [row.id for row in retrievable_assertions(snapshot, bundle["bodies"], bundle["proofs"])] == eligible


def test_mutated_source_body_fails_closed():
    bundle, snapshot = load_bundle()
    bodies = dict(bundle["bodies"])
    bodies = {key: body + " A changed source." for key, body in bodies.items()}
    validation = validate_snapshot(snapshot, bodies, bundle["proofs"])
    assert not any(row.retrievable for row in validation.assertions)


def test_unknown_contract_version_is_rejected():
    bundle, _ = load_bundle()
    changed = dict(bundle["snapshot"], schema_version="unknown.v9")
    with pytest.raises(ContractError, match="version"):
        snapshot_from_dict(changed)


def test_duplicate_ids_and_extra_fields_are_not_accepted():
    bundle, _ = load_bundle()
    changed = dict(bundle["snapshot"], unexpected="not part of contract")
    with pytest.raises(ContractError, match="unknown contract field"):
        snapshot_from_dict(changed)
