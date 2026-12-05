"""Tiny public-API reproduction; not evidence of full-model restoration."""
import os,json,sys
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict
from safetensors.torch import load_file
from adapter_diagnosis import restore_adapter_exact
from resume_contract import equal
R=Path(__file__).resolve().parents[1]
config=LlamaConfig(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=4)
targets=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
def build():
    m=get_peft_model(LlamaForCausalLM(config).to(torch.bfloat16),LoraConfig(r=16,lora_alpha=32,lora_dropout=0,target_modules=targets),autocast_adapter_dtype=False)
    return m
m=build()
with torch.no_grad():
    for p in m.parameters():
        if p.requires_grad:p.copy_(torch.randn_like(p))
folder=R/'raw/tiny_cpu_fixture';assert not folder.exists();m.save_pretrained(folder)
saved=load_file(str(folder/'adapter_model.safetensors'))
corrected=build();ids={n:id(p) for n,p in corrected.named_parameters() if p.requires_grad}
restore_adapter_exact(corrected,folder)
assert equal(saved,get_peft_model_state_dict(corrected))
assert all(id(p)==ids[n] for n,p in corrected.named_parameters() if p.requires_grad)
original=build();original.load_adapter(str(folder),'default',is_trainable=True)
live=get_peft_model_state_dict(original)
assert saved.keys()==live.keys()
rows=[]
for k,a in saved.items():
    b=live[k].detach().cpu();assert a.dtype==torch.bfloat16 and b.dtype==torch.float32
    assert torch.equal(a.double(),b.double())
    rows.append({'name':k,'shape':list(a.shape),'checkpoint_dtype':str(a.dtype),'loaded_dtype':str(b.dtype),'numeric_equal_float64':True,'max_absolute_difference':float((a.double()-b.double()).abs().max()),'differing_elements':int((a.double()!=b.double()).sum())})
assert not torch.cuda.is_initialized()
result={'status':'PASS','scope':'tiny CPU Llama fixture only; full checkpoint GPU load not executed','tensor_count':len(rows),'default_load_dtype_only':True,'corrected_exact_equality':True,'corrected_parameter_identities_preserved':True,'model_forwards':0,'optimizer_steps':0,'cuda_initialized':False,'tensors':rows}
(R/'metrics/tiny_cpu_dtype.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='tensors'},indent=2))
