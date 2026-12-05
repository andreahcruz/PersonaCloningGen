"""CPU-only, immutable source reconciliation and proposed multitask preparation.

No trainer entry point. A failed gate is persisted and never starts GPU work.
"""
import collections, hashlib, json, math, os, platform, re, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

R=Path(__file__).resolve().parents[1]; REPO=R.parents[1]
sys.path.insert(0,str(REPO))
from host_finetune.build_sft_from_cleaned_sources import FALLBACK_TOPIC
from host_finetune.sft_chunk_utils import instruction_for
from host_finetune.relabel_continuations import render_instruction, previous_quote, sentence_final
from host_finetune.train_only_index import blocked_group_ids
from pilot_contract import canonical

FILES={'blog':'jasonlemkin_blog.jsonl','linkedin':'jasonlemkinlinkedin.jsonl','x':'jasonlk_originals.jsonl'}
OWNER='experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl'
RELABEL='experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl'
DISP='experiments/EXP-20261003-003-complete-source-sft-v3/raw/dispositions.jsonl'
REMOVED='experiments/EXP-20261108-007-instruction-pair-v2/raw/removed.jsonl'
GUEST=re.compile(r'(?i)\b(guest post|guest author|written by|contributed by|sponsored post|transcript|full video|podcast|panel discussion|interview|fireside chat)\b|\bwith\b.{0,80}\b(ceo|founder|cfo|president)\b')

def read(p):
    with Path(p).open(encoding='utf-8') as f:return [json.loads(s) for s in f if s.strip()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def jsonl(p,rows):
    with Path(p).open('w',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
def stats(xs):
    xs=sorted(xs)
    return {'n':len(xs),'total':sum(xs),'mean':sum(xs)/len(xs) if xs else None,**{k:xs[max(0,min(len(xs)-1,math.ceil(p*len(xs))-1))] if xs else None for k,p in [('min',0),('p50',.5),('p90',.9),('p95',.95),('p99',.99),('max',1)]}}
def key(x):return hashlib.sha256(('298|'+x['id']).encode()).hexdigest()
def normalized(s):return ' '.join(re.findall(r'\w+',s.casefold()))
def spans(s,n=12):
    w=normalized(s).split();return {tuple(w[i:i+n]) for i in range(len(w)-n+1)}
def derived(body):
    # Prefer a sentence-final paragraph break; avoid decimal/abbreviation splitting.
    cuts=[m.start() for m in re.finditer(r'\n\s*\n',body) if sentence_final(body[:m.start()])]
    cuts=[i for i in cuts if len(body[:i].split())>=40 and len(body[i:].split())>=40]
    if not cuts or not sentence_final(body):return None
    i=min(cuts,key=lambda i:abs(i-1200));a=body[:i].rstrip();b=body[i:].lstrip()
    return a,b,i,len(body)-len(b)

def main():
    assert not (R/'metrics/preparation.json').exists(),'preserve completed preparation'
    import numpy as np
    from sklearn.feature_extraction.text import HashingVectorizer
    from transformers import AutoTokenizer
    source_paths=[REPO/'data/cleaned'/n for n in FILES.values()]+[REPO/p for p in [OWNER,RELABEL,DISP,REMOVED,'data/openai_ft/lemkin_gold_eval.jsonl']]
    hashes={str(p.relative_to(REPO)):sha(p) for p in source_paths}
    dump(R/'raw/input_hashes_before.json',hashes)
    pins=json.loads((R/'config/pins.json').read_text())
    for name,h in pins['tokenizer_hashes'].items():assert sha(Path(pins['tokenizer_path'])/name)==h
    tok=AutoTokenizer.from_pretrained(pins['tokenizer_path'],local_files_only=True);tok.model_max_length=10**9
    owners=read(REPO/OWNER);mapping=collections.defaultdict(set)
    for x in owners[1:]:mapping[(x['source_file'],int(x['source_line']))].add((x['split'],x['group_id']))
    for x in read(REPO/RELABEL)[1:]:assert (x['split'],x['group_id']) in mapping[(x['source_file'],int(x['source_line']))]
    blocked=blocked_group_ids(owners,read(REPO/DISP));removed={x['group_id'] for x in read(REPO/REMOVED)}
    all_docs=[];eligible=[];exclusions=[];denominator=collections.Counter();non_jason=[]
    for medium,name in FILES.items():
        for line,src in enumerate(read(REPO/'data/cleaned'/name),1):
            body=src.get('text' if medium=='x' else 'content','') or ''
            ownership=mapping.get((name,line),set());split,gid=next(iter(ownership)) if len(ownership)==1 else ('unassigned_or_conflicting',None)
            d={'id':f'{medium}:{line}', 'source':medium,'source_file':name,'source_line':line,'group_id':gid,'split':split,'body':body,'body_sha256':hashlib.sha256(body.encode()).hexdigest(),'title':src.get('title','') or '', 'author_evidence':{k:src.get(k) for k in ['author','author_source','username','is_reply','is_repost_or_quote','url']},'ownership_candidates':sorted(ownership)}
            all_docs.append(d)
            if len(body.split())<(12 if medium=='x' else 50):continue
            denominator[medium]+=1
            reasons=[]
            if len(ownership)!=1:reasons.append('missing_or_conflicting_historical_ownership')
            if gid in blocked:reasons.append('gold_contaminated_family')
            if gid in removed:reasons.append('previously_quarantined_family')
            if medium=='linkedin' and src.get('author')!='Jason M. Lemkin':non_jason.append(d['id'])
            if medium=='linkedin' and (src.get('author')!='Jason M. Lemkin' or src.get('author_source')!='html'):reasons.append('linkedin_authorship_not_established')
            if medium=='x' and (src.get('username')!='jasonlk' or src.get('is_reply') or src.get('is_repost_or_quote')):reasons.append('not_original_jason_x')
            if GUEST.search(d['title']+'\n'+body):reasons.append('guest_third_party_or_transcript_marker')
            if re.search(r'(?im)^\s*(?:[A-Z][a-z]+ [A-Z][a-z]+:|\d{1,2}:\d{2}\s)',body):reasons.append('mixed_speaker_or_timestamp_marker')
            if re.search(r'(?i)\b(reposted|reposting|quoted post|quote tweet)\b|^RT\s+@',body):reasons.append('quoted_or_reposted_material')
            if '<|' in body:reasons.append('literal_control_token')
            if re.search(r'(?i)(see more|read more|show more)\s*$|(?:…|\.\.\.)\s*$',body):reasons.append('possibly_incomplete_source')
            if medium=='blog' and (not d['title'].strip() or '\n' in d['title']):reasons.append('missing_or_unsafe_title')
            if reasons:exclusions.append({k:v for k,v in d.items() if k!='body'}|{'reasons':reasons});continue
            # Historical template, with its original generic fallback for untitled
            # social posts. Do not use a target-derived prefix as the topic.
            topic=d['title'].strip() if medium=='blog' else FALLBACK_TOPIC[medium]
            instruction=instruction_for(medium,topic)
            if spans(instruction)&spans(body):
                exclusions.append({'id':d['id'],'group_id':gid,'split':split,'reasons':['title_duplicates_supervised_span']});continue
            row={'instruction':instruction,'input':'','output':body,'document_id':d['id']}
            try:c=canonical(tok,row)
            except (AssertionError,ValueError) as exc:
                exclusions.append({'id':d['id'],'group_id':gid,'split':split,'reasons':['canonical_or_capacity_failure'],'detail':str(exc)});continue
            d.update(instruction=instruction,tokens=len(c['input_ids']),supervised=c['supervised'],body_tokens=len(tok(body,add_special_tokens=False)['input_ids']),topic=topic)
            eligible.append(d)
        print('source reconciled',medium,denominator[medium],flush=True)
    assert sum(denominator.values())==24235,dict(denominator)
    assert len(non_jason)==48,len(non_jason)
    jsonl(R/'raw/length_eligible_ownership.jsonl',({k:v for k,v in d.items() if k!='body'} for d in all_docs if len(d['body'].split())>=(12 if d['source']=='x' else 50)))
    # Screen against every written record, including rejected and unassigned rows.
    hv=HashingVectorizer(n_features=2**18,alternate_sign=False,ngram_range=(3,3),binary=True,norm='l2',dtype=np.float32)
    matrix=hv.transform(d['body'] for d in all_docs);lookup={d['id']:i for i,d in enumerate(all_docs)}
    exact=collections.defaultdict(list)
    for i,d in enumerate(all_docs):exact[normalized(d['body'])].append(i)
    admitted=[];duplicates=[]
    for off in range(0,len(eligible),64):
        block=eligible[off:off+64];sim=(hv.transform(d['body'] for d in block)@matrix.T).tocsr()
        for j,d in enumerate(block):
            hits={int(i):float(v) for i,v in zip(sim[j].indices,sim[j].data) if v>=.80 and i!=lookup[d['id']]}
            hits.update({i:1.0 for i in exact[normalized(d['body'])] if i!=lookup[d['id']]})
            # Reject uncertain ownership matches too; no implicit split assignment.
            cross=[{'id':all_docs[i]['id'],'split':all_docs[i]['split'],'group_id':all_docs[i]['group_id'],'similarity':v} for i,v in hits.items() if all_docs[i]['split']!=d['split']]
            if cross:duplicates.append({'id':d['id'],'group_id':d['group_id'],'split':d['split'],'reasons':['cross_split_or_unknown_duplicate'],'matches':cross})
            else:admitted.append(d)
        if off%1024==0:print('duplicate screen',off,len(eligible),flush=True)
    # Family-level quarantine prevents siblings reintroducing excluded material.
    quarantine={d['group_id'] for d in exclusions+duplicates if d.get('group_id')}
    selected=[]
    for d in admitted:
        if d['group_id'] in quarantine:exclusions.append({'id':d['id'],'group_id':d['group_id'],'split':d['split'],'reasons':['excluded_family_sibling']})
        else:selected.append(d)
    jsonl(R/'raw/exclusions.jsonl',exclusions);jsonl(R/'raw/duplicate_exclusions.jsonl',duplicates)
    jsonl(R/'config/documents.jsonl',selected)
    ownership={s:{'documents':len([d for d in selected if d['split']==s]),'families':len({d['group_id'] for d in selected if d['split']==s}),'sources':dict(collections.Counter(d['source'] for d in selected if d['split']==s)),'target_tokens':stats([d['body_tokens'] for d in selected if d['split']==s]),'chat_tokens':stats([d['tokens'] for d in selected if d['split']==s])} for s in ['train','validation','test']}
    rows=[];derivation_exclusions=[]
    for d in selected:
        if d['split']!='train':continue
        base={'source':d['source'],'source_file':d['source_file'],'source_line':d['source_line'],'group_id':d['group_id'],'split':'train','source_document_id':d['id'],'source_sha256':d['body_sha256'],'input':''}
        rows.append(base|{'id':d['id']+':complete','task':'complete_article' if d['source']=='blog' else 'complete_short','instruction':d['instruction'],'output':d['body'],'span':[0,len(d['body'])]})
        pieces=derived(d['body']) if d['source']=='blog' else None
        if pieces:
            a,b,cut,start=pieces
            for task,target,span,inst in [('opening',a,[0,len(a)],render_instruction('blog',d['topic'],'',True)),('continuation',b,[start,len(d['body'])],render_instruction('blog',d['topic'],previous_quote(a),False))]:
                if spans(inst)&spans(target):
                    derivation_exclusions.append({'id':d['id'],'task':task,'reason':'prompt_target_12word_overlap'});continue
                rows.append(base|{'id':d['id']+':'+task,'task':task,'instruction':inst,'output':target,'span':span})
    canonical_failures=[]
    for row in rows:
        try:
            c=canonical(tok,row|{'document_id':row['id']});row.update(tokens=len(c['input_ids']),supervised_tokens=c['supervised'])
        except (AssertionError,ValueError) as e:canonical_failures.append({'id':row['id'],'error':str(e)})
    jsonl(R/'config/task_pool.jsonl',rows);jsonl(R/'raw/derived_exclusions.jsonl',derivation_exclusions)
    report={'status':'PREPARED_NOT_TRAINING_CLEARED','length_denominator':dict(denominator),'length_eligible_total':sum(denominator.values()),'non_jason_linkedin':non_jason,'ownership':ownership,'exclusions_primary':dict(collections.Counter(d['reasons'][0] for d in exclusions+duplicates)),'cross_split_duplicate_documents':len(duplicates),'task_pool':{t:{'examples':len([r for r in rows if r['task']==t]),'tokens':stats([r.get('supervised_tokens',0) for r in rows if r['task']==t])} for t in ['complete_article','complete_short','opening','continuation']},'canonical_failures':canonical_failures,'limitations':['Blog bylines not independently verified; lexical guest/quote screens are conservative, not authorship certification.','Near duplicates use exact normalized equality plus hashed trigram cosine>=0.80, not semantic equivalence.','Social instructions use historical generic fallback, not target-prefix titles.','Prepared counts are post-exclusion corpus counts, not actual training exposure.']}
    dump(R/'metrics/preparation.json',report)
    assert all(sha(REPO/p)==h for p,h in hashes.items())
    dump(R/'raw/input_integrity.json',{'status':'PASS','files':len(hashes)})
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
