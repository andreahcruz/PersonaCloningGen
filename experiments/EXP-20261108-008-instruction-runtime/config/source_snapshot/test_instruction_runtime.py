from host_finetune.instruction_runtime import selection

def test_smoke_selection_never_reads_test_or_changes_roles():
    rows=[];owners=[]
    for split in ["train","validation","test"]:
        for role in ["unchanged","opening","continuation"]:
            for i in range(20):rows.append({"sft_role":role,"output":"x"*(i+1)});owners.append({"split":split})
    chosen=selection(rows,owners)
    assert len(chosen)==42
    assert all(owners[i]["split"]!="test" for i in chosen)
    for role in ["unchanged","opening","continuation"]:
        assert sum(rows[i]["sft_role"]==role and owners[i]["split"]=="train" for i in chosen)==12
        assert sum(rows[i]["sft_role"]==role and owners[i]["split"]=="validation" for i in chosen)==2
