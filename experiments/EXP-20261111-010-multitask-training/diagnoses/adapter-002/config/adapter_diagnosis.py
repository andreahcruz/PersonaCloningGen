"""No forward/update diagnostic; public PEFT dtype-preserving correction."""
import inspect,json
import torch
from safetensors.torch import load_file
from peft import get_peft_model_state_dict
from transformers import TrainerState
from resume_contract import equal,load_rng,normalize_rng,capture_rng,restore_rng
from resources import dump,sha

class DiagnosisComplete(BaseException):pass

def align_destination_dtype(model, saved):
    """Give existing parameters the checkpoint dtype without replacing the Parameter objects.

    load_state_dict copies into the destination dtype. A fresh FP32 LoRA would therefore
    cast the BF16 checkpoint on the way in, and autocast_adapter_dtype=False does not
    cast it back. This only changes destination storage before that public load.
    """
    current=get_peft_model_state_dict(model)
    params=dict(model.named_parameters())
    changed=[]
    for name,tensor in saved.items():
        if current[name].dtype==tensor.dtype:continue
        parameter_name=name.replace('.lora_A.weight','.lora_A.default.weight').replace('.lora_B.weight','.lora_B.default.weight')
        parameter=params[parameter_name]
        identity=id(parameter)
        changed.append({'name':name,'parameter_name':parameter_name,'from_dtype':str(parameter.dtype),'to_dtype':str(tensor.dtype)})
        parameter.data=parameter.data.to(dtype=tensor.dtype)
        assert id(parameter)==identity
    return changed

def restore_adapter_exact(model, checkpoint):
    """Use on the original BF16 adapter before optimizer/RNG restoration."""
    saved=load_file(str(checkpoint/'adapter_model.safetensors'),device='cpu')
    current=get_peft_model_state_dict(model)
    assert set(current)==set(saved)
    changed=align_destination_dtype(model,saved)
    current=get_peft_model_state_dict(model)
    assert all(current[k].dtype==v.dtype for k,v in saved.items()),'requires original adapter dtype before loading'
    result=model.load_adapter(str(checkpoint),'default',is_trainable=True,autocast_adapter_dtype=False)
    assert equal(saved,get_peft_model_state_dict(model)),'exact restored adapter mismatch'
    result=dict(result) if isinstance(result,dict) else {'load_result':str(result)}
    result['destination_dtype_alignment']=changed
    return result

def compare(model,saved,identities):
    live=get_peft_model_state_dict(model);params=dict(model.named_parameters());rows=[]
    for name in sorted(saved.keys()|live.keys()):
        a=saved.get(name);b=live.get(name);pn=name.replace('.lora_A.weight','.lora_A.default.weight').replace('.lora_B.weight','.lora_B.default.weight')
        p=params.get(pn);row={'name':name,'parameter_name':pn,'checkpoint_shape':list(a.shape) if a is not None else None,'loaded_shape':list(b.shape) if b is not None else None,'checkpoint_dtype':str(a.dtype) if a is not None else None,'loaded_dtype':str(b.dtype) if b is not None else None,'identity_preserved':p is not None and id(p)==identities.get(pn),'trainable':p.requires_grad if p is not None else False}
        if a is None or b is None:row['category']='D_missing_or_unexpected'
        elif a.shape!=b.shape or p is None:row['category']='C_mapping'
        else:
            x=a.double();y=b.detach().cpu().double();diff=x-y
            row.update(common_dtype='float64_lossless_for_bf16_fp32',numeric_equal=torch.equal(x,y),max_absolute_difference=float(diff.abs().max()),differing_elements=int((x!=y).sum()),mapping_matches=p.data_ptr()==b.data_ptr())
            row['category']='exact' if equal(a,b) else ('A_dtype_only' if row['numeric_equal'] else 'numeric_mismatch_requires_diagnosis')
        rows.append(row)
    return rows

def diagnose(t,checkpoint,report,root):
    def forbidden(*a,**kw):raise AssertionError('diagnosis prohibits forward/update/save/evaluation')
    t.model.register_forward_pre_hook(forbidden)
    t.evaluate=forbidden;t.save_model=forbidden
    saved=load_file(str(checkpoint/'adapter_model.safetensors'),device='cpu')
    ids={n:id(p) for n,p in t.model.named_parameters() if p.requires_grad}
    assert len(ids)==len(saved)==448
    report['diagnostic_loader']={'bound_method':str(t.model.load_adapter),'signature':str(inspect.signature(t.model.load_adapter)),'corrected_arguments':{'adapter_name':'default','is_trainable':True,'autocast_adapter_dtype':False},'original_arguments':{'adapter_name':'default','is_trainable':True,'autocast_adapter_dtype':'omitted (default True)'}}
    report['destination_dtype_alignment']=restore_adapter_exact(t.model,checkpoint).get('destination_dtype_alignment',[])
    corrected=compare(t.model,saved,ids);dump(root/'metrics/corrected_tensors.json',corrected)
    assert all(x['category']=='exact' and x['identity_preserved'] and x['mapping_matches'] and x['trainable'] for x in corrected)
    t.create_optimizer_and_scheduler(num_training_steps=250)
    t.optimizer.step=forbidden
    t._load_optimizer_and_scheduler(str(checkpoint))
    params={n:p for n,p in t.model.named_parameters() if p.requires_grad}
    grouped=[p for g in t.optimizer.param_groups for p in g['params']]
    assert len(grouped)==len(params) and {id(p) for p in grouped}=={id(p) for p in params.values()}
    assert all(id(p)==ids[n] for n,p in params.items())
    expected_opt=torch.load(checkpoint/'optimizer.pt',map_location='cpu',weights_only=True)
    assert equal(expected_opt,t.optimizer.state_dict())
    mapping=[]
    reverse={id(p):n for n,p in params.items()}
    for gi,g in enumerate(t.optimizer.param_groups):
        for pos,p in enumerate(g['params']):
            state=t.optimizer.state[p];assert int(state['step'])==50
            assert state['state1'].numel()==p.numel() and state['state2'].numel()==p.numel()
            mapping.append({'group':gi,'position':pos,'parameter_name':reverse[id(p)],'checkpoint_state_id':expected_opt['param_groups'][gi]['params'][pos],'step':int(state['step']),'parameter_dtype':str(p.dtype),'shape':list(p.shape),'reference_matches':True})
    dump(root/'metrics/optimizer_mapping.json',mapping)
    t.state=TrainerState.load_from_json(str(checkpoint/'trainer_state.json'))
    assert t.state.global_step==50 and t.state.epoch==.2 and t.cursor==800
    rng=normalize_rng(load_rng(checkpoint/'rng_state.pth'));restore_rng(rng)
    assert equal(rng,capture_rng());t.verify_resume()
    assert equal(rng,capture_rng())
    assert equal(expected_opt,t.optimizer.state_dict())
    report['corrected_verification']={'exact_adapter':True,'parameter_mapping_and_identity':True,'optimizer_state_and_references':True,'scheduler':True,'rng':True,'global_step':50,'plan_index':800,'optimizer_updates':0,'model_forwards':0,'adapter_sha256':sha(checkpoint/'adapter_model.safetensors')}
    # Reproduce the original Transformers path only after corrected-state checks.
    # This changes only disposable in-memory dtype; no forward or save is allowed.
    t._load_from_checkpoint(str(checkpoint))
    original=compare(t.model,saved,ids);dump(root/'metrics/original_loader_tensors.json',original)
    assert all(x['category']=='A_dtype_only' and x['identity_preserved'] and x['mapping_matches'] for x in original),'different cause: inspect tensor evidence'
    assert equal(expected_opt,t.optimizer.state_dict()),'diagnostic changed optimizer state'
    restore_rng(rng);assert equal(rng,capture_rng())
    report['diagnosis']={'root_cause':'default PEFT adapter BF16-to-FP32 promotion','tensor_count':len(original),'dtype_only_count':sum(x['category']=='A_dtype_only' for x in original),'differing_elements':sum(x['differing_elements'] for x in original),'max_absolute_difference':max(x['max_absolute_difference'] for x in original),'corrected_exact_count':sum(x['category']=='exact' for x in corrected),'optimizer_updates':0,'model_forwards':0,'validation_calls':0}
    report['status']='PASS'
    dump(root/'metrics/diagnosis.json',report)
    raise DiagnosisComplete()
