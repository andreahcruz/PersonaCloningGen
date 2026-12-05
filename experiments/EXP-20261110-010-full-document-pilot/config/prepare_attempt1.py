"""Deterministic, CPU-only full-document derivative and pre-training eval freeze."""
import collections, hashlib, json, math, os, re, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
R=Path(__file__).resolve().parents[1];REPO=R.parents[1];sys.path.insert(0,str(REPO))
from transformers import AutoTokenizer
from host_finetune.train_only_index import blocked_group_ids
from pilot_contract import canonical

FILES={'blog':'jasonlemkin_blog.jsonl','linkedin':'jasonlemkinlinkedin.jsonl','x':'jasonlk_originals.jsonl'}
QUOTAS={'train':{'blog':256,'linkedin':96,'x':32},'validation':{'blog':16,'linkedin':6,'x':2},'test':{'blog':8,'linkedin':2,'x':2}}
TOPICS=[('sales hiring and management',r'\b(sales|quota|sdr|account executive|vp sales)\b'),
 ('customer retention and success',r'\b(churn|retention|customer success|renewal|nrr)\b'),
 ('fundraising and venture investing',r'\b(fundrais|venture|investor|valuation|vc|capital)\w*'),
 ('founder leadership and hiring',r'\b(founder|hiring|ceo|leader|recruit|team|employee)\w*'),
 ('SaaS pricing and growth',r'\b(pricing|price|growth|arr|revenue|saas)\b'),
 ('AI and product execution',r'\b(ai|agent|product|software|engineer)\w*')]
GUEST=re.compile(r'(?i)\b(guest post|guest author|written by|contributed by|sponsored post|transcript|full video|podcast|panel discussion|interview|fireside chat)\b|\bwith\b.{0,80}\b(ceo|founder|cfo|president)\b')
PROMO=re.compile(r'(?i)\b(register now|buy tickets|early.bird|sponsor prices|attendee registrations|use code)\b')
def read(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def jsonl(p,rows):Path(p).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
def key(x):return hashlib.sha256((x['id']+'|298').encode()).hexdigest()
def topic(body):return next((name for name,pat in TOPICS if re.search(pat,body,re.I)),'practical SaaS founder advice')
def bucket(n):return next((str(k) for k in [256,512,1024,2048,4096,8192,16384] if n<=k),'over')
def stratified(pool,n):
    bins=collections.defaultdict(list)
    for d in sorted(pool,key=key):bins[(bucket(d['tokens']),d['topic'])].append(d)
    chosen=[]
    while len(chosen)<n and any(bins.values()):
        for k in sorted(bins):
            if bins[k] and len(chosen)<n:chosen.append(bins[k].pop(0))
    return chosen

def main():
    assert not (R/'config/frozen.json').exists(),'do not mutate frozen pilot'
    owners=read(REPO/'experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl')
    mapping=collections.defaultdict(set)
    for o in owners[1:]:mapping[(o['source_file'],int(o['source_line']))].add((o['split'],o['group_id']))
    dispositions=read(REPO/'experiments/EXP-20261003-003-complete-source-sft-v3/raw/dispositions.jsonl')
    gold=blocked_group_ids(owners,dispositions)
    removed={x['group_id'] for x in read(REPO/'experiments/EXP-20261108-007-instruction-pair-v2/raw/removed.jsonl')}
    tok=AutoTokenizer.from_pretrained(REPO/'host_finetune/output/lemkin_lora_relabel',local_files_only=True)
    tok.model_max_length=10**9
    all_docs=[];excluded=[];candidates=[]
    for platform,name in FILES.items():
        for line,src in enumerate(read(REPO/'data/cleaned'/name),1):
            body=src.get('text' if platform=='x' else 'content','')
            if not body.strip():continue
            owner=mapping.get((name,line),set());split,gid=next(iter(owner)) if len(owner)==1 else ('ambiguous_or_unassigned',None)
            d={'id':f'{platform}:{line}:{hashlib.sha256(body.encode()).hexdigest()[:12]}','source':platform,'source_file':name,'source_line':line,'split':split,'group_id':gid,'body':body,'body_sha256':hashlib.sha256(body.encode()).hexdigest(),'topic':topic(body),'title':src.get('title',''),'author_evidence':('user attests Jason authorship of blog corpus; conflicting explicit markers excluded' if platform=='blog' else {k:src.get(k) for k in ['author','author_source','username','url','id','is_reply','is_repost_or_quote'] if k in src})}
            all_docs.append(d);reason=None
            if len(body.split())<(50 if platform!='x' else 25):reason='too_short_for_pilot'
            elif len(owner)!=1:reason='ambiguous_or_missing_existing_ownership'
            elif gid in gold or gid in removed:reason='gold_or_previous_excluded_family'
            elif platform=='linkedin' and (src.get('author')!='Jason M. Lemkin' or src.get('author_source')!='html'):reason='not_explicit_target_author'
            elif platform=='x' and (src.get('username')!='jasonlk' or src.get('is_reply') or src.get('is_repost_or_quote')):reason='not_original_target_author'
            elif GUEST.search(d['title']+'\n'+body[:500]):reason='explicit_guest_transcript_or_interview_marker'
            elif re.search(r'(?im)^\s*(?:[A-Z][a-z]+ [A-Z][a-z]+:|\d{1,2}:\d{2}\s)',body):reason='dialogue_or_timestamp_markers'
            elif PROMO.search(body):reason='promotional_call_to_action'
            elif re.search(r'(?i)(see more|read more|show more)\s*$|(?:…|\.\.\.)\s*$',body):reason='possibly_incomplete_extraction'
            elif '<|' in body:reason='special_token_literal'
            elif platform=='blog' and (not d['title'].strip() or '\n' in d['title']):reason='missing_or_unsafe_publication_title'
            if reason:excluded.append({'id':d['id'],'reason':reason,'source_file':name,'source_line':line,'group_id':gid});continue
            d['instruction']=(f"Write a complete blog post in Jason Lemkin's authorial voice about: {d['title']}. Preserve a clear beginning, development, and ending." if platform=='blog' else f"Write a self-contained {'LinkedIn' if platform=='linkedin' else 'X'} post in Jason Lemkin's voice about {d['topic']}.")
            row={'instruction':d['instruction'],'input':'','output':body,'document_id':d['id']}
            try:c=canonical(tok,row)
            except (AssertionError,ValueError) as e:excluded.append({'id':d['id'],'reason':'canonical_contract_or_capacity','detail':str(e)});continue
            d.update(tokens=len(c['input_ids']),supervised_tokens=c['supervised'])
            candidates.append(d)
    # Shortlist more than the desired pilot before a conservative cross-corpus
    # duplicate query. All sources and every existing split remain in the index.
    shortlist=[]
    for split,quotas in QUOTAS.items():
        for platform,n in quotas.items():shortlist+=stratified([d for d in candidates if d['split']==split and d['source']==platform],n*5)
    hv=HashingVectorizer(n_features=2**18,alternate_sign=False,ngram_range=(3,3),binary=True,norm='l2',dtype=np.float32)
    corpus=hv.transform(d['body'] for d in all_docs);lookup={d['id']:i for i,d in enumerate(all_docs)}
    unique=[];duplicate_report=[]
    for off in range(0,len(shortlist),32):
        block=shortlist[off:off+32];sim=(hv.transform(d['body'] for d in block)@corpus.T).tocsr()
        for j,d in enumerate(block):
            pairs=[(int(i),float(s)) for i,s in zip(sim[j].indices,sim[j].data) if i!=lookup[d['id']] and s>=.80]
            if pairs:
                duplicate_report.append({'id':d['id'],'reason':'conservative_near_duplicate_any_source_or_split','matches':[{'id':all_docs[i]['id'],'split':all_docs[i]['split'],'cosine':s} for i,s in pairs[:12]]})
            else:unique.append(d)
    selected=[];used_groups=set()
    for split,quotas in QUOTAS.items():
        for platform,n in quotas.items():
            pool=[d for d in unique if d['split']==split and d['source']==platform and d['group_id'] not in used_groups]
            if split=='test':pool=[d for d in pool if d['tokens']<=1400]
            take=[]
            for d in stratified(pool,len(pool)):
                if d['group_id'] not in used_groups:take.append(d);used_groups.add(d['group_id'])
                if len(take)==n:break
            assert len(take)==n,(split,platform,len(take),n)
            selected+=take
    assert len(selected)==420 and len({d['body_sha256'] for d in selected})==420
    rows=[{'instruction':d['instruction'],'input':'','output':d['body'],'source':d['source'],'source_file':d['source_file'],'source_line':d['source_line'],'sft_role':'unchanged','document_id':d['id']} for d in selected]
    jsonl(R/'config/dataset.jsonl',rows)
    assignments=[{'record_type':'meta','dataset_sha256':sha(R/'config/dataset.jsonl'),'n_rows':len(rows)}]+[{'row_index':i,'split':d['split'],'group_id':d['group_id']} for i,d in enumerate(selected)]
    jsonl(R/'config/splits.jsonl',assignments)
    jsonl(R/'raw/provenance.jsonl',[{k:v for k,v in d.items() if k!='body'} for d in selected]);jsonl(R/'raw/exclusions.jsonl',excluded);jsonl(R/'raw/duplicate_exclusions.jsonl',duplicate_report)
    jsonl(R/'config/canonical_records.jsonl',[canonical(tok,row) for row in rows])
    # Eight held-out source families, selected without prospective model outputs.
    suite=[]
    for platform,n in [('blog',6),('linkedin',1),('x',1)]:
        pool=[d for d in selected if d['split']=='test' and d['source']==platform and d['tokens']<=1800]
        take=sorted(pool,key=key)[:n];assert len(take)==n,('heldout length budget',platform,len(take))
        for d in take:suite.append({'id':d['id'],'group_id':d['group_id'],'source':platform,'prompt':d['instruction'],'reference_text':d['body'],'max_new_tokens':1024 if platform=='blog' else (384 if platform=='linkedin' else 192),'seed':42})
    jsonl(R/'config/evaluation_suite.jsonl',suite)
    protocol={'version':'full-document-pilot.v1','authors':'blog user-attested; LinkedIn explicit html Jason M. Lemkin; X explicit original jasonlk','target':'entire existing cleaned source record, byte-exact target; no new body cleaning/chunking','topic_construction':'blogs use independently recorded titles; social broad categories derived by frozen keyword rules, no target excerpts; not independent publication metadata','topic_rules':TOPICS,'quotas':QUOTAS,'steps':24,'epochs':1,'distinct_train':384,'batch':1,'accumulation':16,'max_seq_length':16384,'padding':'dynamic, batch1; packing off','near_duplicate_definition':'conservative normalized binary hashed word-trigram cosine>=0.80 against all cleaned written records; exclude candidate if any other record matches, including same split','validation_interval':8,'checkpoint_interval':8,'train_logging_interval':1,'safety':'startupRAM>=16GiB;runtime>=4;GPUheadroom>=1.5;commit<90%;30min per worker; stop on failure','acceptance':'safe completion, exact supervision, checkpoint/reload, final validation<=initial+0.1, no major repetition/format regression, plausible held-out quality benefit required before scaling','step_budget_rationale':'384 distinct train docs /16=24 optimizer steps in one pass; no repeated cycling to reach100'}
    evaluation={'version':'pilot-eval.v1','suite_hash':sha(R/'config/evaluation_suite.jsonl'),'arms':['unchanged_base','pilot'],'seeds':[42],'generation':{'temperature':0.7,'top_p':0.9,'repetition_penalty':1.15,'max_context':16384,'budgets':'fixed per prompt; no hidden truncation'},'judge':{'model':'qwen2.5:14b','digest':'7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6','seed':298,'temperature':0,'num_ctx':4096,'num_predict':768,'blind':'anonymous randomized A/B, no arm names; reference is evidence data'},'dimensions':['author_style','organization_coherence','instruction_adherence','topic_relevance','factual_support'],'factual_interpretation':'unsupported by frozen reference is not necessarily false; source is not exhaustive world evidence','diagnostics':['repeated_4gram_fraction','premature_stop','stop_reason','words','tokens','style_distance_to_train_only_profile'],'statistics':'paired by source family;95% percentile bootstrap10000 seed298; small descriptive pilot; no statistical significance claim','scaling':'only plausible quality benefit and no major regression; successful training alone is insufficient'}
    dump(R/'config/pilot_protocol.json',protocol);dump(R/'config/evaluation_protocol.json',evaluation)
    distributions={'selected':420,'splits':dict(collections.Counter(d['split'] for d in selected)),'sources':dict(collections.Counter(d['source'] for d in selected)),'by_split_source':{s:dict(collections.Counter(d['source'] for d in selected if d['split']==s)) for s in QUOTAS},'length_buckets':dict(collections.Counter(bucket(d['tokens']) for d in selected)),'tokens_min_median_max':[min(d['tokens'] for d in selected),float(np.median([d['tokens'] for d in selected])),max(d['tokens'] for d in selected)],'topics':dict(collections.Counter(d['topic'] for d in selected)),'excluded_by_reason':dict(collections.Counter(d['reason'] for d in excluded)),'near_duplicate_candidates_excluded':len(duplicate_report),'shortlist_checked':len(shortlist),'full_corpus_records_queried':len(all_docs),'ownership_reassigned':0}
    dump(R/'metrics/dataset_preparation.json',distributions)
    frozen={str(p.relative_to(R)):sha(p) for p in (R/'config').glob('*.json*') if p.name!='frozen.json'}
    dump(R/'config/frozen.json',frozen)
    print(json.dumps(distributions,indent=2))
if __name__=='__main__':main()
