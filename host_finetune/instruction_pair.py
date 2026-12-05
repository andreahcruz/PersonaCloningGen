"""Deterministic paired prompt derivative. Never loads weights or changes inputs."""
from __future__ import annotations
import argparse, ast, hashlib, json, platform, subprocess, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from host_finetune.llama_chat_format import training_text_from_row, unsloth_response_markers

VERSION = "instruction-pair.v1"
BASE = Path("experiments/EXP-20261003-004-relabel-continuations/raw")
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(s): return " ".join(s.casefold().split())
def read(p): return [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]
def leak(instruction, target):
    words = target.split()[:12]
    return len(words) >= 8 and norm(" ".join(words)) in norm(instruction)

def corrected(row, source):
    """Only explicit publication metadata supplies topic; never summarize the answer."""
    role = row.get("sft_role")
    if role not in {"unchanged", "opening", "continuation"}: return None, "unknown_task"
    if row.get("source") != "blog": return None, "independent_topic_requires_review"
    title = source.get("title")
    if not isinstance(title, str) or not title.strip(): return None, "missing_publication_title"
    title = title.strip()
    if any(x in title for x in ("<|", "\n", "\r")): return None, "unsafe_title"
    if leak(title, row["output"]): return None, "title_answer_prefix_requires_review"
    if role == "unchanged":
        if norm(source.get("content", "")) != norm(row["output"]): return None, "standalone_scope_requires_review"
        instruction = f"Write a blog post in the style of Jason Lemkin about: {title}"
    elif role == "opening":
        instruction = f"Write only the opening section, in the style of Jason Lemkin, of a blog post about: {title}."
    else:
        marker = "Previous section ending: "
        if marker not in row["instruction"]: return None, "missing_continuation_context"
        context = row["instruction"].split(marker, 1)[1]
        instruction = f"Continue this blog post in the style of Jason Lemkin about: {title}. {marker}{context}"
    if leak(instruction, row["output"]): return None, "prompt_answer_prefix_requires_review"
    return instruction, None

def distribution(values):
    v=sorted(values)
    return {"n":len(v),"min":v[0],"p50":v[len(v)//2],"p95":v[int(.95*(len(v)-1))],"max":v[-1],"sum":sum(v)} if v else None

def mask_function(tokenizer):
    # Execute only the installed pure masking functions, avoiding GPU-patching imports.
    import torch, importlib.util
    p=Path(importlib.util.find_spec("unsloth_zoo").origin).parent / "dataset_utils.py"
    tree=ast.parse(p.read_text(encoding="utf-8"))
    names={"_longest_common_sublist","_find_common_token_ids","train_on_responses_only"}
    module=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
    namespace={"torch":torch};exec(compile(module,str(p),"exec"),namespace)
    u,a=unsloth_response_markers(tokenizer)
    return namespace["train_on_responses_only"](None,instruction_part=u,response_part=a,tokenizer=tokenizer,return_function=True),p

def build(out, tokenizer_path):
    from transformers import AutoTokenizer, DataCollatorForSeq2Seq
    if out.exists(): raise ValueError("Output exists; use a new version")
    rows=read(BASE/"dataset.jsonl"); assignments=read(BASE/"split_assignments.jsonl")[1:]
    assert len(rows)==len(assignments)
    sources={f:read(Path("data/cleaned")/f) for f in {r["source_file"] for r in rows}}
    protected=[BASE/"dataset.jsonl",BASE/"split_assignments.jsonl",Path("data/openai_ft/lemkin_gold_eval.jsonl")]+list(Path("data/cleaned").glob("*.jsonl"))+list(Path("data").glob("*.jsonl"))
    hashes={str(p):sha(p) for p in protected}
    tok=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    masking,mask_path=mask_function(tok)
    header=tok(unsloth_response_markers(tok)[1],add_special_tokens=False)["input_ids"]
    arms={"control":[],"independent":[]};owners=[];lineage=[];excluded=[];counts=Counter();before=Counter();lengths=defaultdict(list);examples=[];batches=[]
    for i,(r,a) in enumerate(zip(rows,assignments)):
        assert a["row_index"]==i
        key=f"{a['split']}:{r['source']}:{r['sft_role']}";before[key]+=1
        source=sources[r["source_file"]][int(r["source_line"])-1]
        instruction,reason=corrected(r,source)
        if reason: excluded.append({"parent_row_index":i,"stratum":key,"reason":reason});continue
        candidates=[dict(r,task_type=r["sft_role"]),dict(r,instruction=instruction,task_type=r["sft_role"])]
        encoded=[]
        for candidate in candidates:
            ids=tok(training_text_from_row(tok,candidate["instruction"],candidate.get("input", ""),candidate["output"]),add_special_tokens=False)["input_ids"]
            labels=masking({"input_ids":[ids]})["labels"][0]
            starts=[j+len(header) for j in range(len(ids)-len(header)) if ids[j:j+len(header)]==header]
            assert len(starts)==1
            start=starts[0];assert labels[:start]==[-100]*start and labels[start:]==ids[start:] and ids[-1]==tok.eos_token_id
            encoded.append({"input_ids":ids,"labels":labels,"attention_mask":[1]*len(ids)})
        if any(len(e["input_ids"])>512 for e in encoded): excluded.append({"parent_row_index":i,"stratum":key,"reason":"paired_context_overflow"});continue
        assert [x for x in encoded[0]["labels"] if x!=-100]==[x for x in encoded[1]["labels"] if x!=-100]
        index=len(owners);counts[key]+=1
        for name,candidate,e in zip(arms,candidates,encoded):
            arms[name].append(candidate)
            for metric,value in [("full_tokens",len(e["input_ids"])),("prompt_tokens",sum(x==-100 for x in e["labels"])),("supervised_tokens",sum(x!=-100 for x in e["labels"]))]:lengths[f"{name}:{a['split']}:{metric}"].append(value)
        owners.append(dict(a,row_index=index,parent_row_index=i))
        lineage.append({"row_index":index,"parent_row_index":i,"source_file":r["source_file"],"source_line":r["source_line"],"source_record_sha256":hashlib.sha256(json.dumps(source,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),"target_sha256":hashlib.sha256(r["output"].encode()).hexdigest(),"group_id":a["group_id"],"split":a["split"],"topic_field":"title","task_type":r["sft_role"],"audience":None,"thesis":None,"key_points":None,"desired_length":None})
        if a["split"]=="train" and len(examples)<8:examples.append({"parent_row_index":i,"original":r["instruction"],"corrected":instruction,"task_type":r["sft_role"]})
        if len(batches)<8:batches.extend(encoded)
    for field in ["group_id"]:
        mapping=defaultdict(set)
        for a in owners:mapping[a[field]].add(a["split"])
        assert all(len(v)==1 for v in mapping.values())
    parents=defaultdict(set);targets=defaultdict(set)
    for r,a in zip(arms["control"],owners):parents[(r["source_file"],r["source_line"])].add(a["split"]);targets[norm(r["output"])].add(a["split"])
    assert all(len(v)==1 for v in list(parents.values())+list(targets.values()))
    batch=DataCollatorForSeq2Seq(tok)(batches);assert (batch["labels"][batch["attention_mask"]==0]==-100).all()
    for folder in ["raw","config","metrics"]:(out/folder).mkdir(parents=True,exist_ok=False)
    def dump(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    def jsonl(p,records):p.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf-8")
    for name,rs in arms.items():
        p=out/"raw"/f"{name}.jsonl";jsonl(p,rs)
        jsonl(out/"raw"/f"{name}_splits.jsonl",[{"record_type":"meta","dataset_sha256":sha(p),"n_rows":len(owners)},*owners])
    jsonl(out/"raw/lineage.jsonl",lineage);jsonl(out/"raw/quarantine.jsonl",excluded);dump(out/"raw/examples.json",examples)
    report={"version":VERSION,"before":dict(before),"included":dict(counts),"quarantine":dict(Counter(r["reason"] for r in excluded)),"lengths":{k:distribution(v) for k,v in lengths.items()},"leakage":{name:{split:{"n":sum(a["split"]==split for a in owners),"prefix_hits":sum(a["split"]==split and leak(r["instruction"],r["output"]) for r,a in zip(rs,owners))} for split in ["train","validation","test"]} for name,rs in arms.items()},"supervised_token_delta":0,"checks":{"identical_targets":True,"parent_and_group_ownership":True,"normalized_exact_overlap_absent":True,"near_duplicate_overlap":"subset of unchanged parent targets and ownership; cannot introduce new pairs","actual_mask_all_admitted_rows":True,"padding_mask":True,"max_length":512}}
    dump(out/"metrics/preparation.json",report)
    config={"base_model":"unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit","base_revision":None,"lora_r":16,"lora_alpha":32,"lora_dropout":0,"bias":"none","target_modules":["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],"learning_rate":1e-4,"optimizer":"adamw_8bit","num_epochs":2,"per_device_batch":1,"gradient_accumulation":16,"max_seq_length":512,"packing":False,"seed":42,"warmup_ratio":.03,"lr_scheduler_type":"cosine","max_grad_norm":.3,"save_steps":400,"eval_steps":400,"load_best_model_at_end":True,"trainable":False,"blocker":"Base revision must be resolved and pinned before training authorization"}
    dump(out/"config/training_plan.json",config)
    tokenizer_hashes={str(p):sha(p) for p in Path(tokenizer_path).glob("*") if p.name in {"tokenizer.json","tokenizer_config.json","chat_template.jinja"}}
    packages=subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True);(out/"config/packages.txt").write_text(packages,encoding="utf8")
    assert hashes=={str(p):sha(p) for p in protected}
    provenance={"protected_hashes":hashes,"tokenizer_hashes":tokenizer_hashes,"mask_source_sha256":sha(mask_path),"builder_sha256":sha(__file__),"output_hashes":{str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file()}}
    dump(out/"raw/provenance.json",provenance)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    manifest={"experiment_id":out.name,"timestamp":datetime.now(timezone.utc).isoformat(),"status":"prepared_no_training","git":{"commit":commit,"dirty":True},"execution_commands":[subprocess.list2cmdline([sys.executable,"-B","-m","host_finetune.instruction_pair","--out",str(out),"--tokenizer",str(tokenizer_path)])],"data":{"source_manifest":"raw/provenance.json","source_hashes":hashes,"processed_dataset_hash":{n:sha(out/"raw"/f"{n}.jsonl") for n in arms},"split_manifest_hash":{n:sha(out/"raw"/f"{n}_splits.jsonl") for n in arms},"gold_eval_hash":sha("data/openai_ft/lemkin_gold_eval.jsonl")},"rag":{k:"n/a: no retrieval" for k in ["persona_profile_hash","chroma_collection","index_version_or_snapshot","embedding_model"]},"model":{"model_name":config["base_model"],"model_or_adapter_hash":"n/a: no weights loaded; tokenizer hashes in provenance","config":config,"random_seed":42},"evaluation":{"evaluator_commit":commit,"judge_model":"n/a: no model evaluation","judge_config":"n/a"},"environment":{"python_version":sys.version,"package_snapshot":"config/packages.txt","hardware":platform.platform()+" CPU only"},"outputs":{"raw":["raw/provenance.json","raw/lineage.jsonl","raw/quarantine.jsonl"],"metrics":["metrics/preparation.json"],"warnings_and_failures":["Publication title is independent metadata, not independent authorship verification.","Blog-only paired subset; no full-corpus or social-media causal claim.","Base revision unresolved; training not authorized."]}}
    import yaml
    (out/"manifest.yaml").write_text(yaml.safe_dump(manifest,sort_keys=False,allow_unicode=True),encoding="utf8")
    print(json.dumps({"included":dict(counts),"quarantine":report["quarantine"],"leakage":report["leakage"]},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--tokenizer",type=Path,required=True);a=p.parse_args();build(a.out,a.tokenizer)
