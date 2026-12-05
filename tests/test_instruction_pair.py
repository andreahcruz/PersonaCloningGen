from host_finetune.instruction_pair import corrected, leak

def row(role="unchanged"):
    return dict(source="blog", sft_role=role, instruction='Old topic. Previous section ending: "Earlier evidence."', output="A complete original target with enough words to check prefix leakage safely.")

def test_standalone_uses_title_and_preserves_source():
    r=row();s={"title":"Hiring a first sales leader", "content":r["output"]};before=dict(r)
    prompt,reason=corrected(r,s)
    assert reason is None and "Hiring a first sales leader" in prompt
    assert r==before and not leak(prompt,r["output"])

def test_title_containing_answer_is_quarantined():
    r=row();assert corrected(r,{"title":r["output"],"content":r["output"]})[1]=="title_answer_prefix_requires_review"

def test_untitled_social_not_summarized_from_answer():
    r=row();r["source"]="x";assert corrected(r,{"text":r["output"]})[0] is None

def test_continuation_context_is_retained_verbatim():
    r=row("continuation");p,e=corrected(r,{"title":"Sales hiring"})
    assert e is None and p.endswith('Previous section ending: "Earlier evidence."') and p.startswith("Continue")

def test_missing_context_and_scope_fail_closed():
    r=row("continuation");r["instruction"]="Continue";assert corrected(r,{"title":"Hiring"})[1]=="missing_continuation_context"
    assert corrected(row(),{"title":"Hiring","content":"different body"})[1]=="standalone_scope_requires_review"

def test_opening_retains_scope_and_no_invented_brief():
    p,e=corrected(row("opening"),{"title":"Hiring"});assert e is None and "only the opening section" in p
    assert "Audience" not in p and "Key points" not in p


def test_prepared_pair_targets_lineage_and_hashes():
    import json, hashlib
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]/"experiments/EXP-20261108-005-instruction-pair-v1"
    read=lambda p:[json.loads(l) for l in p.open(encoding="utf8") if l.strip()]
    a=read(root/"raw/control.jsonl");b=read(root/"raw/independent.jsonl")
    x=read(root/"raw/control_splits.jsonl");y=read(root/"raw/independent_splits.jsonl")
    assert len(a)==len(b)==11187 and x[1:]==y[1:]
    for left,right,owner,lineage in zip(a,b,x[1:],read(root/"raw/lineage.jsonl")):
        assert left["output"]==right["output"] and left["task_type"]==right["task_type"]
        assert owner["group_id"]==lineage["group_id"] and owner["split"]==lineage["split"]
        assert hashlib.sha256(left["output"].encode()).hexdigest()==lineage["target_sha256"]
    for name,meta in [("control",x[0]),("independent",y[0])]:
        assert hashlib.sha256((root/f"raw/{name}.jsonl").read_bytes()).hexdigest()==meta["dataset_sha256"]
    provenance=json.loads((root/"raw/provenance.json").read_text())
    for path,digest in provenance["protected_hashes"].items():
        assert hashlib.sha256((root.parents[1]/path).read_bytes()).hexdigest()==digest
