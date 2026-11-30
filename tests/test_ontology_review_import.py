import json

import pytest

from research.ontology_validation import digest
from tools.import_ontology_calibration_review import import_labels


def fixture_run(tmp_path):
    run = tmp_path / 'run'
    (run / 'results').mkdir(parents=True)
    claim = {'text': 'synthetic claim'}
    source_id, body = 'source:test', 'synthetic-body-hash'
    key = digest({'source': source_id, 'body': body, 'claim': claim})
    row = {'claim_id': key, 'source_id': source_id, 'source_sha256': body, 'claim': claim}
    (run / 'results' / (key + '.json')).write_text(json.dumps(row))
    (run / 'calibration-cases.json').write_text('[]')
    decision = {'claim_id': key, 'label': 'unsure', 'reviewer': 'fixture reviewer',
                'reference': 'test only'}
    return run, decision


def test_unsure_review_retains_exact_identity_and_never_grants_publication(tmp_path):
    run, decision = fixture_run(tmp_path)
    out = tmp_path / 'review-v1.json'
    import_labels(run, [decision], out)
    case = json.loads(out.read_text())[0]
    assert case['case_id'] == decision['claim_id']
    assert case['human_label'] == 'unsure'
    assert case['label_scope'] == 'calibration only; distinct from ontology publication'


def test_same_version_cannot_silently_overwrite_existing_review(tmp_path):
    run, decision = fixture_run(tmp_path)
    previous = tmp_path / 'review-v1.json'
    import_labels(run, [decision], previous)
    out = tmp_path / 'review-v2.json'
    with pytest.raises(ValueError, match='Duplicate or unknown'):
        import_labels(run, [{**decision, 'label': 'accept'}], out, previous)
    assert not out.exists()
