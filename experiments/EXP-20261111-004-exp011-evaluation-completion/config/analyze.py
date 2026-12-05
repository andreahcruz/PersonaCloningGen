"""Prespecified paired family analysis; uncalibrated judge channels stay missing."""
import collections,hashlib,json,random,re
import numpy as np
from execution import E as R,V,PARENT,obj,read,dump,cell_path,sha

def interval(rows,field,cluster='family_id',draws=10000):
    groups=collections.defaultdict(list)
    for r in rows:groups[r[cluster]].append(float(r[field]))
    values=np.array([np.mean(v) for v in groups.values()]);n=len(values)
    if not n:return None
    rng=np.random.default_rng(298);samples=np.mean(values[rng.integers(0,n,size=(draws,n))],axis=1)
    return {'paired_mean':float(np.mean(values)),'ci95':np.quantile(samples,[.025,.975]).tolist(),'families':n,'bootstrap_draws':draws,'scope':'descriptive exploratory; zero-containing interval is not equivalence'}

def features(c,case):
    words=re.findall(r"\b[\w’'-]+\b",c['text'].lower());ngrams=[tuple(words[i:i+4]) for i in range(max(0,len(words)-3))]
    counts=collections.Counter(ngrams);repeated=sum(n-1 for n in counts.values())
    personal=re.findall(r'[^.!?\n]*(?:\bI\b|\bmy\b|\bwe\b|\bour\b)[^.!?\n]*[.!?]?',c['text'],re.I)
    history=[s.strip() for s in personal if re.search(r'\b(met|sold|founded|raised|started|acquired|worked|attended|invested|launched|joined|had|was|were)\b',s,re.I)]
    return {'words':len(c['text'].split()),'tokens':c['output_tokens'],'cap':int(c['cap_terminated']),'terminal':int(c['ended_on_eot'] or c['ended_on_eos']),'repeated_4gram_fraction':repeated/max(1,len(ngrams)),'within_word_range':int(case['min_words']<=len(c['text'].split())<=case['max_words']),'personal_history_flags':len(history),'personal_history_sentences':history,'paragraphs':len([p for p in c['text'].split('\n\n') if p.strip()]),'seconds':c['seconds']}

def length_sensitivity(rows):
    if len(rows)<10:return {'status':'insufficient complete calibrated pairs'}
    cats=sorted({x['category'] for x in rows});X=np.array([[1,x['dlogwords'],x['dcap']]+[float(x['category']==c) for c in cats[1:]] for x in rows]);y=np.array([x['difference'] for x in rows]);rank=np.linalg.matrix_rank(X)
    if rank<X.shape[1]:return {'status':'rank deficient','rank':int(rank)}
    # Average predicted category effect at zero length/cap differences.
    target=np.array([1,0,0]+[1/len(cats)]*(len(cats)-1));rng=np.random.default_rng(298);vals=[]
    for _ in range(2500):
        idx=rng.integers(0,len(rows),len(rows))
        if np.linalg.matrix_rank(X[idx])==X.shape[1]:vals.append(float(target@np.linalg.lstsq(X[idx],y[idx],rcond=None)[0]))
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    return {'status':'computed','adjusted_difference':float(target@beta),'ci95':np.quantile(vals,[.025,.975]).tolist() if vals else None,'valid_bootstraps':len(vals),'scope':'post-treatment sensitivity, not causal correction'}

def main():
    cases=read(PARENT/'config/suite.jsonl');key=obj(PARENT/'config/private_arm_key.json');arms={v:k for k,v in key.items()};p_hash=sha(PARENT/'config/protocol.json');gate=obj(V/'metrics/calibration_gate_v2.json');cells=[];missing=[];pairs=[];score_rows=[];statuses=collections.Counter();invalid_attempts=0;fact_counts=collections.Counter()
    for case in cases:
        for mode in ['fixed','completion']:
            if mode=='completion' and case['completion_budget'] is None:continue
            byarm={}
            for arm in ['base','adapter']:
                path=cell_path(mode,arms[arm],case['id'])
                if not path.exists():missing.append([case['id'],mode,arm]);continue
                c=obj(path);assert c['seed']==case['seed'] and c['family_id']==case['group_id'] and c['protocol_sha256']==p_hash
                assert c['output_tokens']==len(c['output_ids']) and c['output_tokens']<=c['budget'] and c['text'].strip()
                f=features(c,case);row={'case_id':case['id'],'family_id':case['group_id'],'category':case['category'],'topic':case['topic'],'mode':mode,'arm':arm,**f};cells.append(row);byarm[arm]=(c,row)
            if len(byarm)!=2:continue
            assert byarm['base'][0]['input_ids_sha256']==byarm['adapter'][0]['input_ids_sha256']
            pair={'case_id':case['id'],'family_id':case['group_id'],'category':case['category'],'topic':case['topic'],'mode':mode}
            for field in ['words','tokens','cap','terminal','repeated_4gram_fraction','within_word_range','personal_history_flags']:pair['d_'+field]=byarm['adapter'][1][field]-byarm['base'][1][field]
            pairs.append(pair)
            for component in ['style','quality','facts']:
                path=V/'raw/scores'/mode/case['id']/f'{component}.json'
                if not path.exists():statuses[component+':missing']+=1;continue
                s=obj(path);statuses[component+':'+s['status']]+=1;invalid_attempts+=sum(not x.get('valid',False) for x in s.get('attempts',[]))
                if not gate['components'][component]['pass']:assert s['status']=='not_scored_calibration_failed';continue
                if s['status']!='valid':continue
                if component=='facts':
                    for claim in s['result']['claims']:fact_counts[claim['label']]+=1
                    continue
                kp=path.with_name(component+'_key.json')
                if kp.exists():order=obj(kp)['anonymous_key']
                else:
                    shuffled=['M0','M1'];random.Random(case['seed']+int(mode=='completion')).shuffle(shuffled);order=dict(zip('AB',shuffled))
                sides={key[b]:s['result'][a] for a,b in order.items()}
                for dim in (['author_style'] if component=='style' else ['coherence','topic_relevance','instruction_adherence']):
                    a,b=byarm['adapter'][1],byarm['base'][1]
                    score_rows.append({**pair,'metric':dim,'base':sides['base'][dim],'adapter':sides['adapter'][dim],'difference':sides['adapter'][dim]-sides['base'][dim],'dlogwords':np.log1p(a['words'])-np.log1p(b['words']),'dcap':a['cap']-b['cap']})
    aggregates={};effects={};quality={}
    for mode in ['fixed','completion']:
        aggregates[mode]={};effects[mode]={};quality[mode]={}
        for category in ['all']+sorted({c['category'] for c in cases}):
            subset=[x for x in cells if x['mode']==mode and (category=='all' or x['category']==category)]
            if not subset:continue
            ag={}
            for arm in ['base','adapter']:
                rows=[x for x in subset if x['arm']==arm];words=[x['words'] for x in rows]
                if not rows:
                    ag[arm]={'n':0,'status':'missing generation arm'};continue
                ag[arm]={'n':len(rows),'mean_words':float(np.mean(words)),'median_words':float(np.median(words)),'word_range':[min(words),max(words)],'mean_tokens':float(np.mean([x['tokens'] for x in rows])),'cap_hits':sum(x['cap'] for x in rows),'terminal_outputs':sum(x['terminal'] for x in rows),'word_range_passes':sum(x['within_word_range'] for x in rows),'mean_repeated_4gram_fraction':float(np.mean([x['repeated_4gram_fraction'] for x in rows])),'personal_history_flagged_outputs':sum(x['personal_history_flags']>0 for x in rows),'total_tokens':sum(x['tokens'] for x in rows),'generation_seconds':sum(x['seconds'] for x in rows),'first_8_word_unique_fraction':len({tuple(obj(cell_path(mode,arms[arm],x['case_id']))['text'].lower().split()[:8]) for x in rows})/len(rows)}
                ag[arm]['generation_tokens_per_second']=ag[arm]['total_tokens']/ag[arm]['generation_seconds']
            aggregates[mode][category]=ag
            pr=[x for x in pairs if x['mode']==mode and (category=='all' or x['category']==category)]
            effects[mode][category]={f:interval(pr,'d_'+f) for f in ['words','tokens','cap','terminal','repeated_4gram_fraction','within_word_range','personal_history_flags']}
            quality[mode][category]={}
            for dim in obj(PARENT/'config/protocol.json')['primary']:
                rows=[x for x in score_rows if x['mode']==mode and x['metric']==dim and (category=='all' or x['category']==category)]
                quality[mode][category][dim]={'n':len(rows),'base':float(np.mean([x['base'] for x in rows])) if rows else None,'adapter':float(np.mean([x['adapter'] for x in rows])) if rows else None,'effect':interval(rows,'difference'),'length_sensitivity':length_sensitivity(rows) if category=='all' else None,'status':'exploratory calibrated' if rows else 'not estimable: calibration failed or missing scores'}
    completion_changes=[]
    for case in cases:
        for arm in ['base','adapter']:
            rows=[x for x in cells if x['case_id']==case['id'] and x['arm']==arm]
            if len(rows)!=2:continue
            a=next(x for x in rows if x['mode']=='completion');b=next(x for x in rows if x['mode']=='fixed')
            completion_changes.append({'case_id':case['id'],'family_id':case['group_id'],'arm':arm,'fixed_cap':b['cap'],'extended_cap':a['cap'],'extended_terminal':a['terminal'],'d_words':a['words']-b['words'],'d_repetition':a['repeated_4gram_fraction']-b['repeated_4gram_fraction']})
    resource=[]
    for d in sorted((R/'raw/jobs').iterdir()):
        if not (d/'status.json').exists():continue
        rows=obj(d/'resources.json') if (d/'resources.json').exists() else []
        resource.append({'job':d.name,'status':obj(d/'status.json'),'samples':len(rows),'peak_device_mib':max((x['gpu_used_mib'] for x in rows),default=None),'min_ram_gib':min((x['ram_available_bytes']/2**30 for x in rows),default=None),'max_commit_fraction':max((x['commit_used_bytes']/x['commit_limit_bytes'] for x in rows),default=None),'min_disk_gib':min((x['disk_free_bytes']/2**30 for x in rows),default=None),'max_pages_input_per_sec':max((x['pages_input_per_sec'] for x in rows if x['pages_input_per_sec'] is not None),default=None)})
    completion_effects={arm:{f:interval([x for x in completion_changes if x['arm']==arm],f) for f in ['d_words','d_repetition']} for arm in ['base','adapter']}
    topic_sensitivity={}
    for mode in ['fixed','completion']:
        pr=[x for x in pairs if x['mode']==mode];n=len({x['topic'] for x in pr})
        topic_sensitivity[mode]={'clusters':n,'status':'computed with equal topic-cluster weights' if n>=5 else 'insufficient topic clusters','effects':{f:interval(pr,'d_'+f,'topic') for f in ['words','cap','repeated_4gram_fraction']} if n>=5 else None}
    coverage=collections.Counter()
    for case in cases:
        for mode in ['fixed','completion']:
            if mode=='completion' and case['completion_budget'] is None:continue
            for component in ['style','quality','facts']:
                path=V/'raw/scores'/mode/case['id']/f'{component}.json'
                coverage[component+':'+(obj(path)['status'] if path.exists() else 'missing')]+=1
    result={'status':'complete generations; judge coverage calibration-limited' if len(cells)==120 else 'partial','generation_cells':len(cells),'families':len({x['family_id'] for x in cells}),'paired_generation_pairs':len(pairs),'missing_generations':missing,'judge_status_counts':dict(coverage),'judge_invalid_attempts_full_suite':invalid_attempts,'calibration':gate,'aggregates':aggregates,'paired_diagnostics':effects,'primary_scores':quality,'facts':dict(fact_counts),'completion_changes':completion_changes,'completion_effects':completion_effects,'topic_sensitivity':topic_sensitivity,'natural_complete_quality_sensitivity':'not estimable when quality calibration fails; EOS/EOT alone is not coherent completion','resources':resource,'limitations':['No independent human-rating validation','No equivalence or confirmatory multiple-comparison inference','Terminal token proves generation stop, not coherent conclusion','Heuristic repetition/personal-history flags are diagnostics, not quality/factual truth','Modes share12families; never120independent prompts','Rubric differs from historical instruction-judge.v3; scores not directly interchangeable']}
    dump(R/'metrics/results.json',result);dump(R/'metrics/response_features.json',cells);dump(R/'metrics/paired_scores.json',score_rows);dump(R/'metrics/paired_generation_diagnostics.json',pairs)
    print({'generation_cells':len(cells),'missing':len(missing),'judge_status_counts':dict(statuses)})

if __name__=='__main__':main()
