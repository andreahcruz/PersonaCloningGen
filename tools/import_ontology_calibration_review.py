#!/usr/bin/env python3
"""Append explicit human calibration labels bound to exact candidate versions.

Input decisions: [{claim_id, label: accept|reject|unsure, reviewer, reference}].
This creates a new case file. It never overwrites the old ledger or marks a
machine-generated record as a human-approved ontology assertion.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.ontology_validation import digest


def import_labels(run: Path, decisions: list[dict], out: Path, base_cases: Path | None = None):
    if out.exists():raise ValueError("Review ledger already exists; use a new version")
    records={}
    for path in (run/'results').glob('*.json'):
        if path.name.startswith('calibration-'):continue
        row=json.loads(path.read_text());records[row['claim_id']]=row
    cases=json.loads((base_cases or run/'calibration-cases.json').read_text())
    seen={case['case_id'] for case in cases}
    if len(seen) != len(cases):
        raise ValueError("Base case ledger has duplicate identities; resolve them explicitly")
    for decision in decisions:
        key=decision['claim_id']
        if key in seen or key not in records:raise ValueError("Duplicate or unknown candidate review")
        seen.add(key)
        row=records[key]
        expected=digest({'source':row['source_id'],'body':row['source_sha256'],'claim':row['claim']})
        if key!=expected:raise ValueError("Candidate changed since its identity was calculated")
        if decision['label'] not in {'accept','reject','unsure'} or not decision.get('reviewer') or not decision.get('reference'):
            raise ValueError("Explicit label, reviewer and review reference required")
        cases.append({'case_id':key,'source_id':row['source_id'],'source_sha256':row['source_sha256'],'claim':row['claim'],
                      'human_label':decision['label'],'reviewer':decision['reviewer'],'review_reference':decision['reference'],
                      'reviewed_at':datetime.now(timezone.utc).isoformat(),'label_scope':'calibration only; distinct from ontology publication'})
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as handle:handle.write(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    return {'case_file':str(out),'new_labels':len(decisions),'total_cases':len(cases)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--decisions',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--base-cases',type=Path,help='Prior reviewed case version when appending another batch')
    args=parser.parse_args()
    print(json.dumps(import_labels(args.run,json.loads(args.decisions.read_text()),args.out,args.base_cases),indent=2))


if __name__=='__main__':main()
