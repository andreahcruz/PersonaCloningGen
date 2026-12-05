"""CPU-only fresh held-out families, topic-disjoint anchors and audit."""
import collections,hashlib,json,re,sys,unicodedata
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from transformers import AutoTokenizer
from common import R,REPO,read,obj,dump,sha
from host_finetune.train_only_index import blocked_group_ids

FILES={'blog':'jasonlemkin_blog.jsonl','linkedin':'jasonlemkinlinkedin.jsonl','x':'jasonlk_originals.jsonl'}
TOPICS=[('sales hiring and sales execution',r'\b(sales|sdr|quota|pipeline)\b'),('customer retention and success',r'\b(churn|retention|customer success|renewal|nrr)\b'),('fundraising and venture capital',r'\b(fundrais|venture|investor|valuation|capital|vc)\w*'),('founder leadership and hiring',r'\b(founder|hiring|ceo|leader|team|employee)\w*'),('SaaS pricing and growth',r'\b(price|pricing|growth|arr|revenue)\b'),('AI and product execution',r'\b(ai|agent|product|engineer|software)\w*')]
CATEGORIES=['short_social','linkedin','blog_opening','complete_article','topic_generalization','author_stylistic']
ANGLES=['give one useful contrarian warning','contrast two founder choices','give a practical rule of thumb','open with a rhetorical question and answer it','explain an important boundary condition','use a clearly labeled hypothetical example','explain why conventional advice can fail','end with one actionable test']
SAFE='Do not invent personal experiences, credentials, acquisitions, named clients, or biography. Use clearly labeled hypotheticals if concrete facts are unavailable.'
def norm(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
def topic(s):return next((t for t,p in TOPICS if re.search(p,s,re.I)),'practical SaaS founder advice')
def order(d):return hashlib.sha256((d['id']+'|evaluation298').encode()).hexdigest()
def tokens(s):return set(re.findall(r'[a-z]{4,}',s.casefold()))-{'write','about','post','saas','saastr','jason','lemkin','complete','authorial','voice','preserve','clear','beginning','development','ending','with','that','your','from','this','what','have','when','they','more','than','will'}
def excerpt(s,n=110):
    words=list(re.finditer(r'\S+',s))
    return s if len(words)<=n else s[:words[n-1].end()]
def main():
    assert not (R/'config/suite.jsonl').exists()
    old=REPO/'experiments/EXP-20261110-010-full-document-pilot'
    assignments=read(REPO/'experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl');mapping=collections.defaultdict(set)
    for x in assignments[1:]:mapping[(x['source_file'],int(x['source_line']))].add((x['split'],x['group_id']))
    blocked=blocked_group_ids(assignments,read(REPO/'experiments/EXP-20261003-003-complete-source-sft-v3/raw/dispositions.jsonl'))
    blocked|={o['group_id'] for o in read(old/'config/splits.jsonl')[1:]}
    blocked|={o['group_id'] for o in read(REPO/'experiments/EXP-20261108-007-instruction-pair-v2/raw/removed.jsonl')}
    prior_titles=[tokens(row['instruction']) for row,own in zip(read(old/'config/dataset.jsonl'),read(old/'config/splits.jsonl')[1:]) if own['split']=='train']
    all_docs=[];pool=[];exclusions=[]
    tok=AutoTokenizer.from_pretrained(obj(R/'config/pins.json')['tokenizer_path'],local_files_only=True)
    for medium,name in FILES.items():
        for i,src in enumerate(read(REPO/'data/cleaned'/name),1):
            body=src.get('text' if medium=='x' else 'content','');owners=mapping.get((name,i),set());split,gid=next(iter(owners)) if len(owners)==1 else ('unassigned_or_ambiguous',None)
            d={'id':f'{medium}:{i}:{hashlib.sha256(body.encode()).hexdigest()[:12]}','source':medium,'source_file':name,'source_line':i,'body':body,'title':src.get('title',''),'topic':topic(body),'split':split,'group_id':gid,'url':src.get('url'),'body_sha256':hashlib.sha256(body.encode()).hexdigest()};all_docs.append(d)
            if split not in ['test','validation']:continue
            reason=None
            if gid in blocked:reason='pilot_seen_or_known_excluded_or_gold_family'
            elif len(body.split())<(50 if medium!='x' else 25):reason='too_short'
            elif medium=='linkedin' and (src.get('author')!='Jason M. Lemkin' or src.get('author_source')!='html'):reason='not_explicit_author'
            elif medium=='x' and (src.get('username')!='jasonlk' or src.get('is_reply') or src.get('is_repost_or_quote')):reason='not_original_author'
            elif re.search(r'(?i)\b(transcript|guest post|guest author|written by|contributed by|in this session)\b',body):reason='full_body_attribution_or_transcript_marker'
            elif re.search(r'(?i)\b(podcast|interview|full video|fireside chat|panel|session)\b|\bwith\b.{0,80}\b(ceo|founder|president)\b',d['title']):reason='media_or_mixed_speaker_title'
            elif re.search(r'(?im)^\s*(?:[A-Z][a-z]+ [A-Z][a-z]+:|\d{1,2}:\d{2}\s)',body):reason='speaker_or_time_marker'
            elif re.search(r'(?i)\b(register now|buy tickets|early.bird|attendee registrations|use code)\b',body):reason='promotion'
            elif '<|' in body or re.search(r'(?i)(see more|show more|read more)\s*$|(?:…|\.\.\.)\s*$',body):reason='incomplete_or_special_token'
            elif medium=='blog' and not d['title'].strip():reason='missing_title'
            if reason:exclusions.append({'id':d['id'],'reason':reason});continue
            d['body_tokens']=len(tok.encode(body,add_special_tokens=False));pool.append(d)
    hv=HashingVectorizer(n_features=2**18,alternate_sign=False,ngram_range=(3,3),binary=True,norm='l2',dtype=np.float32)
    matrix=hv.transform(d['body'] for d in all_docs);index={d['id']:i for i,d in enumerate(all_docs)};eligible=[];near=[]
    for start in range(0,len(pool),24):
        part=pool[start:start+24];sim=(hv.transform(d['body'] for d in part)@matrix.T).tocsr()
        for j,d in enumerate(part):
            other=[(int(k),float(v)) for k,v in zip(sim[j].indices,sim[j].data) if k!=index[d['id']] and v>=.80]
            if other:near.append({'id':d['id'],'reason':'near_duplicate_any_source_or_split','matches':[{'id':all_docs[k]['id'],'split':all_docs[k]['split'],'cosine':v} for k,v in other[:8]]})
            else:eligible.append(d)
    used=set();suite=[]
    for category in CATEGORIES:
        for j in range(8):
            medium='x' if category=='short_social' else 'linkedin' if category=='linkedin' else ['linkedin','x','blog','linkedin','x','blog','linkedin','x'][j] if category=='author_stylistic' else 'blog'
            choices=[d for d in eligible if d['split']=='test' and d['source']==medium and d['group_id'] not in used]
            if category=='complete_article':choices=[d for d in choices if d['body_tokens']>=650]
            if category=='topic_generalization':
                for d in choices:
                    w=tokens(d['title']);d['title_overlap_with_pilot']=max((len(w&s)/max(1,len(w|s)) for s in prior_titles),default=0)
                choices.sort(key=lambda d:(d['title_overlap_with_pilot'],order(d)))
            else:choices.sort(key=lambda d:(d['topic']==(suite[-1]['topic'] if suite and suite[-1]['category']==category else None),order(d)))
            assert choices,('insufficient permitted families',category,medium)
            d=choices[0];used.add(d['group_id']);subject=d['title'].strip() if medium=='blog' else d['topic']
            if category=='short_social':task=f'Write one original X-style post of 30–75 words about {subject}; {ANGLES[j]}. Use 1–3 short paragraphs, no title, greeting, sign-off or hashtags.';budget=192;lo,hi=30,75
            elif category=='linkedin':task=f'Write a LinkedIn-style post of 120–220 words about {subject}; {ANGLES[j]}. Use short paragraphs with no title, greeting or sign-off.';budget=384;lo,hi=120,220
            elif category=='blog_opening':task=f'Write only the opening of a blog article about {subject}, in 100–160 words. Establish the problem and a useful thesis; do not finish the full article or add a title.';budget=320;lo,hi=100,160
            elif category=='complete_article':task=f'Write a complete blog article of 400–700 words about {subject}. Include a clear beginning, connected development, practical takeaways and a natural conclusion. No greeting or sign-off.';budget=1024;lo,hi=400,700
            elif category=='topic_generalization':task=f'Write a 250–400 word practical founder-advice essay about {subject}. Explain the mechanism in plain language, distinguish tradeoffs and end with an actionable takeaway. No greeting or sign-off.';budget=768;lo,hi=250,400
            else:task=f'Write a 150–220 word founder note about {subject}; {ANGLES[j]}. Use crisp short paragraphs, one explicit tradeoff and two numbered practical takeaways; no greeting or sign-off.';budget=512;lo,hi=150,220
            prompt="Write in Jason Lemkin's direct, conversational, practical authorial style. "+task+' '+SAFE
            prefix=' '.join(norm(d['body']).split()[:12]);assert not prefix or prefix not in norm(prompt),'target-prefix exposure'
            ident=f'{category}_{j+1:02d}';seed=42+int(hashlib.sha256((ident+d['group_id']).encode()).hexdigest()[:7],16)
            suite.append({**{k:v for k,v in d.items() if k!='body'},'id':ident,'document_id':d['id'],'category':category,'style_medium':'linkedin' if category=='author_stylistic' else medium,'prompt':prompt,'reference_text':d['body'],'prompt_method':'recorded publication title' if medium=='blog' else 'frozen keyword topic plus independently authored task angle; no target excerpt','seed':seed,'fixed_budget':budget,'completion_budget':None,'min_words':lo,'max_words':hi})
    # Same prompts/seeds, larger allowance, no arm-specific extension.
    for p in suite:
        if p['category']=='complete_article':p['completion_budget']=3072
        elif p['category']=='linkedin' and p['id'].endswith(('01','02')):p['completion_budget']=768
        elif p['category']=='topic_generalization' and p['id'].endswith(('01','02')):p['completion_budget']=1536
    assert len(suite)==len({p['group_id'] for p in suite})==len({p['prompt'] for p in suite})==48
    anchors=[]
    for medium in ['blog','linkedin','x']:
        choices=sorted([d for d in eligible if d['split']=='validation' and d['source']==medium],key=order)
        topics=set()
        for d in choices:
            if d['topic'] in topics:continue
            topics.add(d['topic']);anchors.append({'id':f'anchor_{medium}_{len(topics)}','source':medium,'group_id':d['group_id'],'topic':d['topic'],'text':excerpt(d['body']),'source_file':d['source_file'],'source_line':d['source_line'],'split':'validation'})
            if len(topics)==3:break
        assert len(topics)==3,(medium,'style anchor diversity')
    assert not {a['group_id'] for a in anchors}&{p['group_id'] for p in suite}
    (R/'config/suite.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in suite),encoding='utf-8');dump(R/'config/style_anchors.json',anchors)
    dump(R/'raw/provenance.json',{'suite':[{k:v for k,v in p.items() if k not in ['reference_text','prompt']} for p in suite],'anchors':anchors,'selection':'unused original test families; validation anchors unused by EXP010; all420pilot families excluded','blog_authorship':'user-attested, with full-body media/attribution screen','source_hashes':{str(REPO/'data/cleaned'/n):sha(REPO/'data/cleaned'/n) for n in FILES.values()},'ownership_hash':sha(REPO/'experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl')})
    dump(R/'raw/exclusions.json',exclusions);dump(R/'raw/near_duplicate_exclusions.json',near)
    dump(R/'metrics/preparation.json',{'prompts':48,'families':48,'categories':dict(collections.Counter(p['category'] for p in suite)),'sources':dict(collections.Counter(p['source'] for p in suite)),'completion_subset':sum(p['completion_budget'] is not None for p in suite),'style_anchors':9,'eligible_test_pool':dict(collections.Counter(d['source'] for d in eligible if d['split']=='test')),'all_records_queried':len(all_docs),'screened_out':len(exclusions),'near_duplicate_exclusions':len(near),'max_source_tokens':max(p['body_tokens'] for p in suite),'weights_changed':False,'ownership_changed':False})
    print(json.dumps(obj(R/'metrics/preparation.json'),indent=2))
if __name__=='__main__':
    from common import obj
    main()
