"""CPU-only readiness evidence; never launches training or generation."""
import json, hashlib, math, platform, shutil, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime, timezone
from host_finetune.instruction_pair import read, sha, norm, mask_function
from host_finetune.llama_chat_format import training_text_from_row

PAIR=Path("experiments/EXP-20261108-005-instruction-pair-v1")
OUT=Path("experiments/EXP-20261108-006-instruction-readiness")
REV="f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
def selected(rows, owners):
    return [i for role in ("unchanged","opening","continuation") for i in sorted((i for i,r in enumerate(rows) if owners[i]["split"]=="train" and r["sft_role"]==role),key=lambda i:hashlib.sha256(str(i).encode()).hexdigest())[:34]]
def main():
    from transformers import AutoTokenizer
    import yaml
    if OUT.exists():raise ValueError("new run required")
    for d in ("raw","config","metrics"):(OUT/d).mkdir(parents=True)
    dump=lambda p,v:p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    control=read(PAIR/"raw/control.jsonl"); independent=read(PAIR/"raw/independent.jsonl");owners=read(PAIR/"raw/control_splits.jsonl")[1:]
    assert owners==read(PAIR/"raw/independent_splits.jsonl")[1:]
    provenance=json.loads((PAIR/"raw/provenance.json").read_text(encoding="utf8"))
    protected=dict(provenance["protected_hashes"])
    protected.update({str(p):sha(p) for p in PAIR.rglob("*") if p.is_file()})
    assert all(sha(p)==h for p,h in protected.items())
    snapshot=Path.home()/".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots"/REV
    assert (snapshot/"model.safetensors").is_file()
    tokdir=Path("host_finetune/output/lemkin_lora_relabel")
    tok=AutoTokenizer.from_pretrained(tokdir,local_files_only=True);mask,_=mask_function(tok)
    ids=selected(independent,owners);assert len(ids)==102
    reviews=[]
    for i in ids:
        r=independent[i]
        issues=[]
        if i in [10590,10004,5426,10021,5620,5687,6873,8158,6703,6404,10625,10038,5283,10383,4276,10274,9539,6726]:issues.append("promotional_or_roundup_or_event_context_review")
        if i in [3627,671,2650]:issues.append("insufficient_or_cut_continuation_context")
        if i in [2379,7058,4672,2518,7824,7595,6002,1064,10718]:issues.append("speaker_or_recap_attribution_review")
        if i in [7614,8586,5803,8157]:issues.append("external_visual_or_data_context")
        reviews.append({"row_index":i,"parent_row_index":owners[i]["parent_row_index"],"task":r["sft_role"],"split":"train","original":control[i]["instruction"],"independent":r["instruction"],"target":r["output"],"screening":"requires_review" if issues else "no_obvious_topic_mismatch_in_text_screen","issues":issues,"limits":"Agent text screening, not authenticated author review or external factual verification"})
    (OUT/"raw/sample_review.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in reviews),encoding="utf8")
    stats=defaultdict(list);changed=Counter();groups=defaultdict(set);parents=defaultdict(set)
    for a,b,o in zip(control,independent,owners):
        assert a["output"]==b["output"] and a["sft_role"]==b["sft_role"]
        groups[o["group_id"]].add(o["split"]);parents[(a["source_file"],a["source_line"])].add(o["split"])
        changed[o["split"]]+=a["instruction"]!=b["instruction"]
        supervised=[]
        for name,r in [("control",a),("independent",b)]:
            tokens=tok(training_text_from_row(tok,r["instruction"],r.get("input", ""),r["output"]),add_special_tokens=False)["input_ids"]
            labels=mask({"input_ids":[tokens]})["labels"][0];assert len(tokens)<=512
            supervised.append([x for x in labels if x!=-100]);stats[name+":"+o["split"]].append(len(tokens))
        assert supervised[0]==supervised[1] and supervised[0][-1]==tok.eos_token_id
    assert all(len(s)==1 for s in list(groups.values())+list(parents.values()))
    pins={"model_repo":"unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit","revision":REV,"local_snapshot":str(snapshot),"files":{p.name:sha(p) for p in snapshot.iterdir() if p.is_file()},"tokenizer_path":str(tokdir.resolve()),"tokenizer_hashes":{p.name:sha(p) for p in tokdir.iterdir() if p.name in ["tokenizer.json","tokenizer_config.json","chat_template.jinja"]},"historical_revision_identity":"Current cached snapshot pinned for both new arms; original training revision not proven"}
    dump(OUT/"config/pins.json",pins)
    common={"HF_MODEL_NAME":str(snapshot),"HF_MODEL_REVISION":REV,"FINETUNE_TOKENIZER_PATH":str(tokdir.resolve()),"HF_HUB_OFFLINE":"1","NUM_EPOCHS":"2","TRAIN_OPTIM":"adamw_8bit","MAX_VRAM_FRACTION":"0.85","PER_DEVICE_BATCH":"1","GRAD_ACCUM":"16","EVAL_BATCH_SIZE":"1","EVAL_STEPS":"400","SAVE_STEPS":"400","SAVE_TOTAL_LIMIT":"3","LORA_R":"16","LORA_ALPHA":"32","LORA_DROPOUT":"0","LEARNING_RATE":"1e-4","MAX_SEQ_LENGTH":"512","PACKING":"0","LOAD_BEST_MODEL_AT_END":"1","SKIP_EVAL":"0","TRAIN_DATALOADER_NUM_WORKERS":"0","USE_EXPLICIT_BNB_CONFIG":"1","USE_LIGER_KERNEL":"0","RESUME_FROM_CHECKPOINT":"","PYTHONUTF8":"1"}
    for arm in ("control","independent"):
        env=dict(common,FINETUNE_DATASET=str((PAIR/"raw"/f"{arm}.jsonl").resolve()),SPLIT_MANIFEST=str((PAIR/"raw"/f"{arm}_splits.jsonl").resolve()),ADAPTER_DIR=str((OUT/"future_runs"/arm/"adapter").resolve()))
        dump(OUT/"config"/f"{arm}.json",{"environment":env,"seed":42,"scheduler":"cosine","warmup_ratio":.03,"gradient_clip":.3,"weight_decay":0,"selection":"minimum validation loss; no test use","approval_required":True})
    protocol={"status":"PROPOSED_NOT_EVALUATED","primary":"blinded paired writing-quality mean of coherence, clarity, structure, usefulness (1-5); all cells retained","population":"blog only; primary whole-post generation on untouched test groups after one validation-only checkpoint choice per arm","test_rule":"Do not inspect test bodies or judge results until models, prompts and analysis are locked; never tune from test","dev_rule":"validation for loss/checkpoint choice; designated development material for harness debugging","prompts":"arm-neutral publication title + explicit blog task; use same prompt for both models; freeze test prompt file and hashes before generation","task_scope":{"whole_post":"primary; max_new_tokens 768","opening":"secondary; max_new_tokens 384","continuation":"secondary; existing verified preceding context; max_new_tokens 384"},"generation":{"seeds":[42,43,44],"temperature":.7,"top_p":.9,"repetition_penalty":1.15,"context_length":2048,"retrieval":False},"judge":{"model":"qwen2.5:14b","temperature":0,"seed":298,"blind":"stable randomized A/B order per topic and seed, anonymous ids; no arm names","output_budget":512,"pin_required":"record Ollama digest and calibration artifact before any scoring"},"secondary":["medium-calibrated style distance","factual support against separately frozen source evidence","format compliance","repeated ngram rate","task-paired BERTScore with pinned scorer; diagnostic only","validation loss"],"statistics":{"unit":"source/duplicate family; seeds/tasks nested within family","bootstrap_draws":10000,"seed":298,"interval":"95% percentile of paired independent-minus-control family means","failures":"report count; unavailable judge scores not zero; sensitivity including failed generations at minimum rubric score","multiplicity":"one primary test; secondary exploratory"},"gold":"DEC-012 fixed reused benchmark only; never label independent final test; not used for training/checkpoint selection"}
    dump(OUT/"config/evaluation_protocol.json",protocol)
    report={"readiness":"NOT_READY","sample_n":102,"sample_tasks":dict(Counter(r["task"] for r in reviews)),"sample_flagged":sum(bool(r["issues"]) for r in reviews),"changed_prompts":dict(changed),"token_lengths":{k:{"n":len(v),"max":max(v),"median":sorted(v)[len(v)//2]} for k,v in stats.items()},"pair_checks":"targets, scope, groups, parents, token budget and identical supervision passed","test_content_reviewed":False,"memory":"historical 512/r16/batch1 train feasible on 16GiB; no new GPU smoke performed; no-grad and eval batch1 mitigate known OOM but do not prove resolution","disk_free_bytes":shutil.disk_usage(Path.cwd()).free,"estimated_additional_disk_GiB":"4-8 per arm; 8-16 total excluding existing 5.31GiB base; custom best checkpoints are not rotated; measure before launch","workload":"1158 optimizer steps/arm; 18522 example visits/arm; 1.5-3 GPU-hours/arm planning range, unmeasured","blockers":["Under-specified continuation contexts and guest/promotional source records require reviewed validity policy; preserve v1","102-example review is a text screen, not full semantic/authorship acceptance","Judge digest/calibration and frozen final test prompt artifact not yet pinned","Actual GPU OOM resolution untested; CPU-only boundary retained"],"protected_inputs_unchanged":all(sha(p)==h for p,h in protected.items())}
    dump(OUT/"metrics/readiness.json",report)
    dump(OUT/"raw/protected_hashes.json",protected)
    (OUT/"config/packages.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True))
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    manifest={"experiment_id":OUT.name,"timestamp":datetime.now(timezone.utc).isoformat(),"status":"readiness_failed_no_training","git":{"commit":commit,"dirty":True},"execution_commands":[sys.executable+" -B -m host_finetune.instruction_readiness"],"data":{"source_manifest":"raw/protected_hashes.json","source_hashes":protected,"processed_dataset_hash":{n:sha(PAIR/"raw"/f"{n}.jsonl") for n in ["control","independent"]},"split_manifest_hash":sha(PAIR/"raw/control_splits.jsonl"),"gold_eval_hash":sha("data/openai_ft/lemkin_gold_eval.jsonl")},"rag":{k:"n/a: no retrieval" for k in ["persona_profile_hash","chroma_collection","index_version_or_snapshot","embedding_model"]},"model":{"model_name":pins["model_repo"],"model_or_adapter_hash":pins["files"]["model.safetensors"],"config":"config/control.json and config/independent.json; no weights loaded","random_seed":42},"evaluation":{"evaluator_commit":commit,"judge_model":"n/a: judge planned only","judge_config":"config/evaluation_protocol.json"},"environment":{"python_version":sys.version,"package_snapshot":"config/packages.txt","hardware":platform.platform()+" CPU only"},"outputs":{"raw":["raw/sample_review.jsonl","raw/protected_hashes.json"],"metrics":["metrics/readiness.json"],"warnings_and_failures":report["blockers"]}}
    (OUT/"manifest.yaml").write_text(yaml.safe_dump(manifest,sort_keys=False),encoding="utf8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
