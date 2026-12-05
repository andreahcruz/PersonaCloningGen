"""CPU-only preparation.

Uncertain authorship is held for review and is never admitted. Ordinary blog
records stay eligible under the user-attested corpus policy; a missing byline
is reported and is not itself an exclusion.
"""
import collections,hashlib,json,math,re,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1];REPO=R.parents[1];OLD=REPO/'experiments/EXP-20261111-006-multitask-full-document'
sys.path.insert(0,str(REPO))
from host_finetune.sft_chunk_utils import instruction_for
from host_finetune.build_sft_from_cleaned_sources import FALLBACK_TOPIC
from host_finetune.relabel_continuations import render_instruction,previous_quote
from host_finetune.train_only_index import blocked_group_ids
from pilot_contract import canonical
FILES={'blog':'jasonlemkin_blog.jsonl','linkedin':'jasonlemkinlinkedin.jsonl','x':'jasonlk_originals.jsonl'}
OWNER=REPO/'experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl'
PROV=REPO/'artifacts/refactor/provenance'
def read(p):
    with Path(p).open(encoding='utf-8') as f:return [json.loads(s) for s in f if s.strip()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def jsonl(p,rows):
    with Path(p).open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def norm(s):return ' '.join(s.split()).casefold()
def words(s):return re.findall(r'\w+',s.casefold())
def overlaps(a,b,n=12):
    a,b=words(a),words(b);return bool({tuple(a[i:i+n]) for i in range(len(a)-n+1)}&{tuple(b[i:i+n]) for i in range(len(b)-n+1)})
def stats(xs):
    xs=sorted(xs);return {'n':len(xs),'sum':sum(xs),'min':min(xs) if xs else None,'median':xs[len(xs)//2] if xs else None,'p95':xs[max(0,math.ceil(.95*len(xs))-1)] if xs else None,'max':max(xs) if xs else None}
def order(d):return digest('298|'+d['id'])

ABBREV=re.compile(r'(?i)(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|vs|etc|inc|ltd|no|fig|st)|\b(?:e\.g|i\.e|u\.s)|\b[A-Z])\.$')
def sentence_end(text):
    tail=text.rstrip();core=tail.rstrip('"\u201d\u2019\')]}')
    return bool(re.search(r'[.!?]$',core)) and not bool(re.search(r'(?:\.\.\.|\u2026)$',core)) and not bool(ABBREV.search(core))
def boundaries(body):
    """Conservative ends with offsets; whitespace/structure remains in source."""
    result=[]
    for m in re.finditer(r'[.!?]["\u201d\u2019\')\]}]*(?=\s|$)',body):
        end=m.end()
        if not sentence_end(body[:end]):continue
        # Ellipses and initials/decimals are not sentence-final cut points.
        if end<len(body) and body[end:end+1].isdigit():continue
        suffix=body[end:];following=suffix.lstrip()
        if following and not (following[0].isupper() or following[0].isdigit() or following[0] in '\n#-*\u201c"'):continue
        result.append(end)
    return result
def derive(body):
    """One opening and one adjacent continuation, never arbitrary overlap."""
    ends=boundaries(body);last=ends[-1] if ends else 0
    candidates=[i for i in ends if len(body[:i].split())>=40 and len(body[i:last].split())>=40]
    if not candidates:return []
    structural=[i for i in candidates if re.match(r'[^\S\n]*\n',body[i:])]
    cut=min(structural or candidates,key=lambda i:abs(i-1200))
    start=cut
    while start<len(body) and body[start].isspace():start+=1
    return [('opening',0,cut),('continuation',start,last)]

def attribution(medium,src):
    """Separate known collaborators, explicit third parties, uncertain records, and ordinary sources.

    Blog eligibility follows the established user-attested policy. Missing a byline
    does not move an otherwise ordinary blog into the uncertain hold.
    """
    body=src.get('text' if medium=='x' else 'content','') or '';title=src.get('title','') or '';lead=title+'\n'+body[:700]
    evidence={'metadata':{k:src.get(k) for k in ['author','author_source','username','is_reply','is_repost_or_quote'] if k in src},
              'policy':'user_attested_blog_conflicting_markers_held' if medium=='blog' else 'explicit_social_metadata'}
    if re.search(r'(?i)\bcollaboration with\b.{0,180}(?:Jason|Lemkin)|\bco[- ]authored\b',lead) or (re.search(r'(?i)20vc\s*x\s*saastr',title) and re.search(r'(?i)Harry|Rory|collaboration',body[:700])):
        return 'collaborative_or_mixed','explicit_collaboration',evidence
    # Document-level byline only, not every mention of "written by" in prose.
    by=re.search(r'(?im)^(?:by|written by|guest (?:post|article) by|contributed by)\s+([A-Z][^\n]{2,70})$',body[:400])
    if by:
        evidence['byline']=by.group(1);evidence['byline_status']='target' if re.fullmatch(r'(?i)Jason (?:M\.? )?Lemkin[. ]*',by.group(1)) else 'other'
        if evidence['byline_status']!='target':
            return 'confirmed_third_party','explicit_other_byline',evidence
        confirmed=True
    else:
        confirmed=False;evidence['byline_status']='absent'
    if re.search(r'(?im)^\s*(?:transcript|full transcript)\b',body[:200]):
        return 'uncertain','transcript_heading',evidence
    labels=re.findall(r'(?m)^([A-Z][a-z]+ [A-Z][a-z]+):\s',body)
    labels=[x for x in labels if x not in {'Short Answer','The Setup','Dear SaaStr','Pro Tip','Bottom Line','Key Takeaway','Next Steps'}]
    if len(set(labels))>=2 and len(labels)>=4 and re.search(r'(?i)transcript|interview|conversation',lead):return 'collaborative_or_mixed','contextual_speaker_turns',evidence|{'speakers':labels}
    if medium=='linkedin':
        if src.get('author') and src['author']!='Jason M. Lemkin':return 'confirmed_third_party','other_linkedin_author',evidence
        if src.get('author')=='Jason M. Lemkin' and src.get('author_source')=='html':confirmed=True
        elif src.get('author')=='Jason M. Lemkin':return 'uncertain','linkedin_author_source_not_html',evidence
        else:return 'uncertain','linkedin_author_missing',evidence
    elif medium=='x':
        if src.get('is_repost_or_quote') or re.match(r'(?i)^RT\s+@',body):return 'collaborative_or_mixed','repost_or_quote',evidence
        if src.get('username') and src['username']!='jasonlk':return 'confirmed_third_party','other_x_author',evidence
        if src.get('is_reply'):return 'uncertain','reply_not_established_as_original_post',evidence
        if src.get('username')=='jasonlk':confirmed=True
        else:return 'uncertain','x_username_missing',evidence
    opening=title+'\n'+body[:180]
    if medium=='blog' and evidence['byline_status']!='target' and re.search(r'(?i)\b(?:guest post|guest author|guest article|sponsored post)\b',opening):
        return 'uncertain','guest_marker_in_title_or_opening',evidence
    if confirmed:
        mention=bool(re.search(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',body))
        return ('target_author_mentions_other' if mention else 'confirmed_target_author'),'explicit_target_attribution',evidence
    if re.search(r'(?i)\b(?:he|she|they) (?:shared|explained|discussed)|\b(?:interview|recap|fireside|panel)\b',lead):return 'uncertain','unattributed_recap_or_interview',evidence
    if medium=='blog':
        return 'ordinary_source_record','user_attested_blog_without_conflicting_marker',evidence
    return 'uncertain','missing_explicit_social_attribution',evidence

PRESERVE=['manifest.yaml','final_report.md','notes.md','metrics/preparation.json','metrics/gates.json','metrics/weighting.json','raw/exclusions.jsonl','raw/duplicate_exclusions.jsonl','config/documents.jsonl','config/task_pool.jsonl']
def preserve_hashes():
    return {name:sha(OLD/name) for name in PRESERVE}

def main():
    assert not (R/'metrics/preparation.json').exists(),'preserve completed repair'
    (R/'raw').mkdir(exist_ok=True)
    before=preserve_hashes();dump(R/'raw/exp006_preservation.json',before)
    inputs=[REPO/'data/cleaned'/n for n in FILES.values()]+[OWNER,PROV/'split_manifest.preview.jsonl',PROV/'cleaned_manifest.preview.jsonl',PROV/'balanced_manifest.preview.jsonl',REPO/'data/openai_ft/lemkin_gold_eval.jsonl']
    input_hashes={str(p.relative_to(REPO)).replace('\\','/'):sha(p) for p in inputs};dump(R/'raw/input_hashes_before.json',input_hashes)
    import numpy as np
    from sklearn.feature_extraction.text import HashingVectorizer
    from transformers import AutoTokenizer
    pins=json.loads((R/'config/pins.json').read_text());tok=AutoTokenizer.from_pretrained(pins['tokenizer_path'],local_files_only=True);tok.model_max_length=10**9
    for n,h in pins['tokenizer_hashes'].items():assert sha(Path(pins['tokenizer_path'])/n)==h
    owners=read(OWNER)[1:];mapping=collections.defaultdict(set)
    for o in owners:mapping[(o['source_file'],int(o['source_line']))].add((o['split'],o['group_id']))
    # Preview sidecars are evidence only after matching current text hashes and
    # reproducing each original split row, never a free-standing split authority.
    side=read(PROV/'split_manifest.preview.jsonl');assert len(side)==len(owners)
    for s,o in zip(side,owners):assert (s['legacy_source_file'],s['legacy_source_line'],s['split'],s['group_id'])==(o['source_file'],o['source_line'],o['split'],o['group_id'])
    by_identity=collections.defaultdict(set)
    for s in side:
        for name in ['document_id','source_id','raw_record_id']:by_identity[(name,s[name])].add((s['split'],s['group_id']))
    cleaned={(s['source_file'],s['cleaned_line']):s for s in read(PROV/'cleaned_manifest.preview.jsonl') if s.get('cleaned_line')}
    balance=collections.defaultdict(set)
    for s in read(PROV/'balanced_manifest.preview.jsonl'):balance[(s['legacy_source_file'],s['legacy_source_line'])].add(s['balance_reason'])
    all_docs=[];exact=collections.defaultdict(set)
    for medium,name in FILES.items():
        with (REPO/'data/cleaned'/name).open(encoding='utf-8') as f:
            for line,text in enumerate(f,1):
                if not text.strip():continue
                src=json.loads(text);body=src.get('text' if medium=='x' else 'content','') or '';own=mapping.get((name,line),set());sidecar=cleaned.get((name,line))
                if sidecar:assert sidecar['cleaned_text_sha256']==digest(body)
                d={'id':f'{medium}:{line}','source':medium,'source_file':name,'source_line':line,'body':body,'body_sha256':digest(body),'title':src.get('title','') or '','source_record':src,'original_ownership':sorted(own),'identity':sidecar,'balance_reasons':sorted(balance.get((name,line),[]))}
                all_docs.append(d)
                if len(own)==1:exact[(medium,digest(norm(body)))].update(own)
    ownership=[]
    for d in all_docs:
        own=set(map(tuple,d['original_ownership']));proof=[]
        if not own:
            inferred=set(exact[(d['source'],digest(norm(d['body'])))])
            if inferred:proof.append({'method':'same-medium full whitespace/case-normalized text SHA256','hash':digest(norm(d['body'])),'owners':sorted(inferred)})
            if d['identity']:
                for n in ['document_id','source_id','raw_record_id']:
                    found=by_identity[(n,d['identity'][n])]
                    if found:proof.append({'method':n,'identity':d['identity'][n],'owners':sorted(found)});inferred.update(found)
            own=inferred
        if len(own)==1:d['split'],d['group_id']=next(iter(own))
        else:d['split']='unresolved';d['group_id']=None
        d['ownership_resolution']='original' if d['original_ownership'] else ('deterministic_recovery' if len(own)==1 else 'unresolved')
        d['ownership_proof']=proof
        ownership.append({k:d[k] for k in ['id','source_file','source_line','body_sha256','split','group_id','original_ownership','ownership_resolution','ownership_proof','balance_reasons']})
    jsonl(R/'raw/ownership_resolution.jsonl',ownership)
    blocked=blocked_group_ids([{'record_type':'meta'}]+owners,read(REPO/'experiments/EXP-20261003-003-complete-source-sft-v3/raw/dispositions.jsonl'))
    removed={x['group_id'] for x in read(REPO/'experiments/EXP-20261108-007-instruction-pair-v2/raw/removed.jsonl')}
    ledger=[];predup=[]
    for d in all_docs:
        if len(d['body'].split())<(12 if d['source']=='x' else 50):continue
        cat,rule,evidence=attribution(d['source'],d['source_record']);d.update(authorship=cat,authorship_rule=rule,authorship_evidence=evidence)
        reasons=[]
        if d['split']=='unresolved':reasons.append('unresolved_ownership')
        if d['group_id'] in blocked:reasons.append('gold_family')
        if d['group_id'] in removed:reasons.append('previous_family_quarantine')
        if cat in ['collaborative_or_mixed','confirmed_third_party']:reasons.append(cat)
        if '<|' in d['body']:reasons.append('control_token_literal')
        if re.search(r'(?i)(?:see more|read more|show more)\s*$',d['body']):reasons.append('explicit_incomplete_marker')
        if re.search(r'(?:\.\.\.|\u2026)\s*$',d['body']):reasons.append('ellipsis_completeness_review')
        if d['source']=='blog' and not d['title'].strip():reasons.append('missing_title')
        topic=d['title'].strip() if d['source']=='blog' else FALLBACK_TOPIC[d['source']]
        inst=instruction_for(d['source'],topic);d['topic']=topic;d['instruction']=inst
        if overlaps(inst,d['body']):reasons.append('prompt_target_overlap')
        if not reasons:
            try:
                c=canonical(tok,{'instruction':inst,'input':'','output':d['body'],'document_id':d['id']});d['tokens']=len(c['input_ids']);d['supervised_tokens']=c['supervised']
            except (AssertionError,ValueError) as e:reasons.append('canonical_capacity_failure');d['contract_error']=str(e)
        d['reasons']=reasons;ledger.append(d)
        if not reasons:predup.append(d)
    assert len(ledger)==24235
    print('Reconciled',len(ledger),'duplicate candidates',len(predup),flush=True)
    # Confirm hashed candidates with exact un-hashed word-trigram cosine.
    hv=HashingVectorizer(n_features=2**18,alternate_sign=False,ngram_range=(3,3),binary=True,norm='l2',dtype=np.float32)
    mat=hv.transform(d['body'] for d in all_docs);idx={d['id']:i for i,d in enumerate(all_docs)}
    tri_cache={}
    def tri(i):
        if i not in tri_cache:
            ws=hv.build_analyzer()(all_docs[i]['body']);tri_cache[i]=set(ws)
        return tri_cache[i]
    duplicate_matches={};hash_false=0
    for off in range(0,len(predup),64):
        block=predup[off:off+64];sim=(hv.transform(d['body'] for d in block)@mat.T).tocsr()
        for j,d in enumerate(block):
            hits=[];a=idx[d['id']]
            for i,v in zip(sim[j].indices,sim[j].data):
                if v<.78 or i==a or all_docs[i]['split']==d['split']:continue
                ta,tb=tri(a),tri(i);cos=len(ta&tb)/math.sqrt(len(ta)*len(tb)) if ta and tb else 0
                equal=norm(d['body'])==norm(all_docs[i]['body'])
                if cos>=.8 or equal:hits.append({'id':all_docs[i]['id'],'split':all_docs[i]['split'],'group_id':all_docs[i]['group_id'],'exact':equal,'cosine':cos})
                elif v>=.8:hash_false+=1
            if hits:d['reasons'].append('cross_split_or_unknown_duplicate');duplicate_matches[d['id']]=hits
        if off%2048==0:print('Duplicate audit',off,flush=True)
    quarantine={d['group_id'] for d in ledger if d['reasons'] and d['group_id']}
    admitted=[];review=[]
    for d in ledger:
        if not d['reasons'] and d['group_id'] in quarantine:d['reasons'].append('excluded_family_sibling')
        if d['reasons']:d['disposition']='excluded_or_review'
        elif d['authorship']=='uncertain':d['disposition']='authorship_review';review.append(d)
        else:d['disposition']='admitted';admitted.append(d)
    def slim(d):return {k:v for k,v in d.items() if k not in ['source_record','identity']}
    jsonl(R/'config/admitted_documents.jsonl',map(slim,admitted));jsonl(R/'config/review_documents.jsonl',map(slim,review))
    jsonl(R/'raw/document_ledger.jsonl',({k:v for k,v in slim(d).items() if k!='body'} for d in ledger))
    dump(R/'raw/duplicate_matches.json',duplicate_matches)
    tasksets={};derivation_notes=[]
    for label,docs in [('admitted',admitted),('review_only',review)]:
        rows=[]
        for d in docs:
            if d['split']!='train':continue
            tasks=[('complete_article' if d['source']=='blog' else 'complete_short',0,len(d['body']))]
            if d['source']=='blog':
                derived=derive(d['body'])
                if not derived:derivation_notes.append({'id':d['id'],'task':'opening','reason':'no_natural_boundary_pair'})
                tasks+=derived
            for task,a,b in tasks:
                target=d['body'][a:b];inst=d['instruction']
                if task=='opening':inst=render_instruction('blog',d['topic'],'',True)
                elif task=='continuation':inst=render_instruction('blog',d['topic'],previous_quote(d['body'][:a].rstrip()),False)
                if overlaps(inst,target):derivation_notes.append({'id':d['id'],'task':task,'reason':'prompt_target_overlap'});continue
                row={'id':d['id']+':'+task,'document_id':d['id']+':'+task,'source_document_id':d['id'],'source':d['source'],'source_file':d['source_file'],'source_line':d['source_line'],'group_id':d['group_id'],'source_sha256':d['body_sha256'],'split':'train','admission':label,'task':task,'span':[a,b],'instruction':inst,'input':'','output':target}
                try:c=canonical(tok,row)
                except (AssertionError,ValueError) as e:derivation_notes.append({'id':d['id'],'task':task,'reason':'canonical_capacity','error':str(e)});continue
                row.update(tokens=len(c['input_ids']),supervised_tokens=c['supervised']);rows.append(row)
        tasksets[label]=rows;jsonl(R/f'config/{label}_task_pool.jsonl',rows)
    jsonl(R/'raw/derivation_notes.jsonl',derivation_notes)
    oldex=read(OLD/'raw/exclusions.jsonl')+read(OLD/'raw/duplicate_exclusions.jsonl');newmap={d['id']:d for d in ledger};recovery=[]
    for old in oldex:
        d=newmap[old['id']];reason=old['reasons'][0]
        if d['disposition']=='admitted':classification='C';why='prior exclusion no longer justified; passes repaired admission'
        elif reason in ['missing_or_conflicting_historical_ownership','cross_split_or_unknown_duplicate'] and ('unresolved_ownership' in d['reasons'] or 'cross_split_or_unknown_duplicate' in d['reasons']):classification='B';why='unresolved ownership or cross-split duplicate; retain protection'
        elif d['authorship'] in ['confirmed_third_party','collaborative_or_mixed']:classification='A';why=d['authorship_rule']
        elif reason=='mixed_speaker_or_timestamp_marker' and d['authorship_rule']!='contextual_speaker_turns':classification='C';why='old case-insensitive name regex confounded headings/roles; other admission gates may still block'
        else:classification='D';why='completeness/attribution or another gate still needs review'
        recovery.append({'id':d['id'],'old_primary_reason':reason,'category':classification,'assessment':why,'new_disposition':d['disposition'],'new_reasons':d['reasons'],'ownership_resolution':d['ownership_resolution'],'authorship':d['authorship'],'safely_admitted':d['disposition']=='admitted'})
    jsonl(R/'raw/exclusion_recovery.jsonl',recovery)
    samples=[]
    for reason in sorted({x['old_primary_reason'] for x in recovery}):
        for cat in 'ABCD':
            pool=sorted([x for x in recovery if x['old_primary_reason']==reason and x['category']==cat],key=order)
            for x in pool[:3]:
                d=newmap[x['id']];samples.append(x|{'title':d['title'],'body_start':d['body'][:700],'body_end':d['body'][-450:],'source_file':d['source_file'],'source_line':d['source_line']})
    jsonl(R/'raw/representative_rule_audit.jsonl',samples)
    report={'status':'CPU_PREPARED_PENDING_TESTS','denominator':len(ledger),'authorship':dict(collections.Counter(d['authorship'] for d in ledger)),
      'admitted':{s:{'documents':sum(d['split']==s for d in admitted),'families':len({d['group_id'] for d in admitted if d['split']==s}),'sources':dict(collections.Counter(d['source'] for d in admitted if d['split']==s)),'tokens':stats([d['tokens'] for d in admitted if d['split']==s])} for s in ['train','validation','test']},
      'review_only':{s:dict(collections.Counter(d['source'] for d in review if d['split']==s)) for s in ['train','validation','test']},
      'task_pools':{label:{t:{'examples':sum(x['task']==t for x in rs),'families':len({x['group_id'] for x in rs if x['task']==t}),'target_tokens':stats([x['supervised_tokens'] for x in rs if x['task']==t]),'chat_tokens':stats([x['tokens'] for x in rs if x['task']==t])} for t in ['complete_article','complete_short','opening','continuation']} for label,rs in tasksets.items()},
      'exclusion_recovery':{reason:dict(collections.Counter(x['category'] for x in recovery if x['old_primary_reason']==reason)) for reason in sorted({x['old_primary_reason'] for x in recovery})},
      'safely_admitted_previously_excluded':sum(x['safely_admitted'] for x in recovery),'ownership_recovered_length_eligible':sum(d['ownership_resolution']=='deterministic_recovery' for d in ledger),'ownership_unresolved':sum(d['split']=='unresolved' for d in ledger),'ownership_recovery_methods':dict(collections.Counter(p['method'] for d in ledger if d['ownership_resolution']=='deterministic_recovery' for p in d['ownership_proof'])),
      'balance_unresolved':dict(collections.Counter(r for d in ledger if d['split']=='unresolved' for r in d['balance_reasons'])),
      'hashed_duplicate_false_positive_pairs':hash_false,'duplicate_documents':len(duplicate_matches),'full_corpus':len(all_docs),'excluded_or_review':sum(bool(d['reasons']) for d in ledger),'authorship_review_documents':len(review),
      'byline_policy':'Ordinary cleaned blogs without a byline remain eligible under the previously established user-attested policy. They are labeled ordinary_source_record. A missing byline is not treated as uncertain and is not an exclusion. Known collaborators and explicit third-party bylines are excluded. Uncertain records are withheld and counted. Regex checks do not certify authorship.',
      'ordinary_source_records':sum(d['authorship']=='ordinary_source_record' for d in ledger),'ordinary_source_records_admitted':sum(d['authorship']=='ordinary_source_record' and d['disposition']=='admitted' for d in ledger),'uncertain_withheld':sum(d['authorship']=='uncertain' for d in ledger),'blogs_excluded_only_for_missing_byline':sum(d['source']=='blog' and d['authorship_rule']=='missing_document_byline' for d in ledger),
      'limits':['Metadata and user attestation are not independent authorship certification. No byline is inferred from its absence.','Historical preview lineage was rechecked against current text hashes and authoritative split rows.','Hashing proposes near-duplicate pairs; exact trigram cosine confirms them. Semantic paraphrases can escape.','Review-only and uncertain records are never admitted training rows.']}
    assert preserve_hashes()==before,'EXP-006 evidence changed during preparation'
    assert {p:sha(REPO/p) for p in input_hashes}==input_hashes,'source, split, provenance, or gold bytes changed'
    dump(R/'metrics/preparation.json',report);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
