import json
from pathlib import Path
from host_finetune.instruction_resolve import decision, valid_scores

ROOT=Path("experiments/EXP-20261108-007-instruction-pair-v2")
def records(name):return [json.loads(l) for l in (ROOT/name).open(encoding="utf8") if l.strip()]
def test_dispositions_are_explicit_and_uncertainty_not_promoted():
    assert decision(2379)[0]=="EXCLUDE"
    assert decision(3627)[0]=="MANUAL_REVIEW"
    assert decision(6703)[0]=="MANUAL_REVIEW"
def test_rubric_schema_rejects_missing_boolean_out_of_range():
    good=dict(coherence=4,clarity=4,structure=3,usefulness=4)
    assert valid_scores(good)
    assert not valid_scores(dict(good,clarity=True))
    assert not valid_scores(dict(good,coherence=6))
    assert not valid_scores({"coherence":4})
def test_v2_pair_and_family_quarantine():
    a=records("raw/control.jsonl");b=records("raw/independent.jsonl");x=records("raw/control_splits.jsonl")[1:];y=records("raw/independent_splits.jsonl")[1:]
    assert len(a)==len(b)==len(x) and x==y
    assert all(l["output"]==r["output"] and l["sft_role"]==r["sft_role"] for l,r in zip(a,b))
    ledger=records("raw/dispositions.jsonl");assert len(ledger)==34
    forbidden={r["group_id"] for r in ledger};assert not forbidden.intersection(r["group_id"] for r in x)
    assert all(r["evidence"].get("quote_in_previous_target",True) for r in ledger)
def test_evaluation_fixed_test_only_gold_excluded():
    import hashlib
    protocol=json.loads((ROOT/"config/evaluation_protocol.json").read_text(encoding="utf8"))
    assert hashlib.sha256((ROOT/"config/evaluation_prompts.jsonl").read_bytes()).hexdigest()==protocol["prompt_sha256"]
    prompts=records("config/evaluation_prompts.jsonl");assert prompts and all(p["prompt_tokens"]+p["max_new_tokens"]<=2048 for p in prompts)
    x={r["v1_row_index"]:r for r in records("raw/control_splits.jsonl")[1:]}
    assert all(x[int(p["id"].split("_")[-1])]["split"]=="test" for p in prompts)
    assert len(protocol["judge"]["digest"])==64
