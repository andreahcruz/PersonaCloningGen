"""Read-only model loading and generation only. No optimizer or training entry."""
import importlib.util,os
from stages import snapshot
from pathlib import Path
from common import R,REPO,obj,sha,frozen
def load(blind_id):
    from resources import resources
    from pilot_policy import check
    before=resources();assert not check(before,'generation',startup=True),('startup resource gate',check(before,'generation',startup=True))
    frozen();pins=obj(R/'config/pins.json');identity=obj(R/'config/model_identity.json')
    for root,field in [('local_snapshot','files'),('tokenizer_path','tokenizer_hashes')]:
        for n,h in pins[field].items():assert sha(Path(pins[root])/n)==h
    assert sha(Path(identity['adapter_path'])/'adapter_model.safetensors')==identity['adapter_sha256']
    from unsloth import FastLanguageModel
    import torch
    from transformers import AutoTokenizer,BitsAndBytesConfig
    assert torch.cuda.is_bf16_supported()
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats();snapshot('before_base')
    model,_=FastLanguageModel.from_pretrained(model_name=pins['local_snapshot'],revision=pins['revision'],max_seq_length=16384,dtype=None,quantization_config=q)
    snapshot('after_base',model)
    key=obj(R/'config/private_arm_key.json');assert blind_id in key
    if key[blind_id]=='adapter':
        snapshot('before_adapter',model)
        model.load_adapter(identity['adapter_path'],adapter_name='evaluation');snapshot('after_adapter',model)
        model.set_adapter('evaluation');snapshot('after_set_adapter',model)
    tok=AutoTokenizer.from_pretrained(pins['tokenizer_path'],local_files_only=True);tok.model_max_length=16384
    FastLanguageModel.for_inference(model);model.eval()
    for p in model.parameters():p.requires_grad_(False)
    snapshot('inference_ready',model)
    path=REPO/'experiments/EXP-20261110-005-blackwell-attention/config/candidate.py';spec=importlib.util.spec_from_file_location('immutable_cudnn',path);candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
    return model,tok,candidate
