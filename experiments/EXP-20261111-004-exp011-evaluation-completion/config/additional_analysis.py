"""Claim-level coverage plus paired output-level factual and allowance diagnostics."""
import collections,random,re
from execution import E,V,PARENT,obj,read,dump,cell_path
from analyze import interval

def anonymous_key(case,mode,record,path):
    if 'anonymous_key' in record:return record['anonymous_key']
    keypath=path.with_name('facts_key.json')
    if keypath.exists():return obj(keypath)['anonymous_key']
    arms=['M0','M1'];random.Random(case['seed']+int(mode=='completion')).shuffle(arms);return dict(zip('AB',arms))

def main():
    cases=read(PARENT/'config/suite.jsonl');armkey=obj(PARENT/'config/private_arm_key.json');claims=[];output_rows=[];prefixes=[]
    for case in cases:
        for mode in ['fixed','completion']:
            if mode=='completion' and case['completion_budget'] is None:continue
            path=V/'raw/scores'/mode/case['id']/'facts.json'
            if not path.exists():continue
            record=obj(path)
            if record['status']!='valid':continue
            key=anonymous_key(case,mode,record,path);request={x['id']:x for x in record['request']['claims']}
            for side,blind in key.items():
                cell=obj(cell_path(mode,blind,case['id']));arm=armkey[blind];assigned=[]
                for c in record['result']['claims']:
                    if not c['id'].startswith(side+'_'):continue
                    text=request[c['id']]['text'];personal=bool(re.search(r'\b(I|my|we|our)\b',text,re.I))
                    row={'case_id':case['id'],'family_id':case['group_id'],'category':case['category'],'mode':mode,'arm':arm,**c,'text':text,'first_person_flag':personal};claims.append(row);assigned.append(row)
                output_rows.append({'case_id':case['id'],'family_id':case['group_id'],'category':case['category'],'mode':mode,'arm':arm,'claims_reviewed':len(assigned),'words':len(cell['text'].split()),'any_contradicted':int(any(x['label']=='contradicted' for x in assigned)),'any_unverifiable':int(any(x['label']=='unverifiable' for x in assigned)),'any_first_person_unverifiable':int(any(x['label']=='unverifiable' and x['first_person_flag'] for x in assigned))})
        if case['completion_budget'] is not None:
            for blind,arm in armkey.items():
                a,b=cell_path('fixed',blind,case['id']),cell_path('completion',blind,case['id'])
                if a.exists() and b.exists():
                    x,y=obj(a),obj(b);n=min(len(x['output_ids']),len(y['output_ids']));prefixes.append({'case_id':case['id'],'family_id':case['group_id'],'arm':arm,'prefix_equal':x['output_ids'][:n]==y['output_ids'][:n],'full_tokens_equal':x['output_ids']==y['output_ids'],'fixed_tokens':x['output_tokens'],'completion_tokens':y['output_tokens'],'fixed_cap':x['cap_terminated'],'completion_cap':y['cap_terminated']})
    summaries={};paired={}
    for mode in ['fixed','completion']:
        summaries[mode]={};paired[mode]={}
        for category in ['all']+sorted({x['category'] for x in cases}):
            rows=[r for r in output_rows if r['mode']==mode and (category=='all' or r['category']==category)]
            if not rows:continue
            summaries[mode][category]={}
            for arm in ['base','adapter']:
                rs=[r for r in rows if r['arm']==arm];cs=[r for r in claims if r['mode']==mode and r['arm']==arm and (category=='all' or r['category']==category)]
                summaries[mode][category][arm]={'n_outputs':len(rs),'claims_reviewed':len(cs),'labels':dict(collections.Counter(x['label'] for x in cs)),'any_contradicted':sum(x['any_contradicted'] for x in rs),'any_unverifiable':sum(x['any_unverifiable'] for x in rs),'any_first_person_unverifiable':sum(x['any_first_person_unverifiable'] for x in rs),'reviewed_claims_per100words':100*len(cs)/max(1,sum(x['words'] for x in rs))}
            grouped=collections.defaultdict(dict)
            for row in rows:grouped[row['family_id']][row['arm']]=row
            paired[mode][category]={}
            for dim in ['any_contradicted','any_unverifiable','any_first_person_unverifiable']:
                differences=[{'family_id':family,'difference':a['adapter'][dim]-a['base'][dim]} for family,a in grouped.items() if len(a)==2]
                paired[mode][category][dim]=interval(differences,'difference')
    scores=obj(E/'metrics/paired_scores.json');style_sensitivity={};allowance_scores={}
    for mode in ['fixed','completion']:
        rows=[r for r in scores if r['mode']==mode and r['metric']=='author_style'];subset=[]
        for row in rows:
            cells=[obj(cell_path(mode,a,row['case_id'])) for a in ['M0','M1']]
            if all(not c['cap_terminated'] and(c['ended_on_eot'] or c['ended_on_eos']) for c in cells):subset.append(row)
        style_sensitivity[mode]={'terminal_uncapped_subset':interval(subset,'difference'),'scope':'EOS/EOT subset selected after treatment; not proof of coherent conclusion; selection may bias comparisons.','topic_cluster_sensitivity':interval(rows,'difference','topic') if len({x['topic'] for x in rows})>=5 else None}
    for metric in ['author_style','coherence','topic_relevance','instruction_adherence']:
        grouped=collections.defaultdict(dict)
        for row in scores:
            if row['metric']==metric:grouped[row['family_id']][row['mode']]=row
        changes=[{'family_id':f,'difference':r['completion']['difference']-r['fixed']['difference']} for f,r in grouped.items() if len(r)==2]
        allowance_scores[metric]=interval(changes,'difference')
    dump(E/'metrics/factual_claims.json',claims);dump(E/'metrics/factual_outputs.json',output_rows)
    dump(E/'metrics/additional_results.json',{'facts':summaries,'paired_factual_output_rates':paired,'style_sensitivity':style_sensitivity,'allowance_score_difference_in_differences':allowance_scores,'actual_prefix_comparisons':prefixes,'scope':'Up to8ranked sentences/output, not exhaustive factual accuracy; first-person flag is lexical and not necessarily biographical. Absence of evidence is not contradiction.'})

if __name__=='__main__':main()
