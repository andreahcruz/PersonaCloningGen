"""Descriptive paired pilot analysis; missing work is never scored as zero."""
import hashlib,json,statistics,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];REPO=R.parents[1];sys.path.insert(0,str(REPO))
from pilot_worker import read,dump,frozen
from eval_worker import DIMENSIONS
from host_finetune.instruction_judge import repeated_4gram_fraction
from host_finetune.voice_distance import reference_profile,style_distance
def paired_ci(differences):
    if not differences:return None
    rng=np.random.default_rng(298);a=np.asarray(differences,dtype=float)
    means=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
    return {'mean':float(a.mean()),'low':float(np.percentile(means,2.5)),'high':float(np.percentile(means,97.5)),'n_families':len(a),'interpretation':'exploratory small-pilot descriptive interval; no confirmatory significance claim'}
def main():
    frozen();suite=read(R/'config/evaluation_suite.jsonl');protocol=json.loads((R/'config/evaluation_protocol.json').read_text());missing=[]
    for p in suite:
        h=hashlib.sha256(p['id'].encode()).hexdigest()
        for arm in ['unchanged_base','pilot']:
            if not (R/'raw/generations'/arm/f'{h}.json').exists():missing.append(f'{arm}:{p["id"]}')
        if not (R/'raw/judgments'/f'{h}.json').exists():missing.append(f'judge:{p["id"]}')
    if not (R/'metrics/training.json').exists():missing.append('training')
    if missing:
        dump(R/'metrics/evaluation_status.json',{'status':'NOT_COMPLETED','missing':missing,'quality_conclusion':'No comparison or quality benefit measured.','recommend_scaling':False});return
    dataset=read(R/'config/dataset.jsonl');owners=read(R/'config/splits.jsonl')[1:]
    profiles={s:reference_profile([row['output'] for row,o in zip(dataset,owners) if o['split']=='train' and row['source']==s]) for s in ['blog','linkedin','x']}
    examples=[];pairs={d:[] for d in DIMENSIONS};byarm={a:[] for a in ['unchanged_base','pilot']};invalid=[]
    for p in suite:
        h=hashlib.sha256(p['id'].encode()).hexdigest();judged=json.loads((R/'raw/judgments'/f'{h}.json').read_text())
        if judged['status']!='scored':invalid.append(p['id'])
        scores={arm:judged['scores'][side] for side,arm in judged['anonymous_key'].items()} if judged['status']=='scored' else {}
        cells={}
        for arm in byarm:
            c=json.loads((R/'raw/generations'/arm/f'{h}.json').read_text());words=c['text'].split();c.update(words=len(words),repetition=repeated_4gram_fraction(c['text']),short_output=c['stop_reason']=='EOT_or_EOS' and len(words)<protocol['regression_checks']['short_output_min_words'][p['source']],style_distance=style_distance(c['text'],profiles[p['source']]),judge=scores.get(arm))
            cells[arm]=c;byarm[arm].append(c)
        for d in DIMENSIONS:
            if scores:pairs[d].append(scores['pilot'][d]-scores['unchanged_base'][d])
        examples.append({'id':p['id'],'source':p['source'],'prompt':p['prompt'],'reference':p['reference_text'],'candidates':cells})
    aggregates={arm:{'mean_words':statistics.mean(c['words'] for c in cells),'word_lengths':[c['words'] for c in cells],'token_lengths':[c['output_tokens'] for c in cells],'mean_repetition':statistics.mean(c['repetition'] for c in cells),'short_outputs':sum(c['short_output'] for c in cells),'token_limit_stops':sum(c['stop_reason']=='token_limit' for c in cells),'mean_style_distance_diagnostic':statistics.mean(c['style_distance'] for c in cells if c['style_distance'] is not None),'judge_means':{d:statistics.mean(c['judge'][d] for c in cells if c['judge']) if any(c['judge'] for c in cells) else None for d in DIMENSIONS}} for arm,cells in byarm.items()}
    training=json.loads((R/'metrics/training.json').read_text());stable=training['status']=='PASS' and training['validation_loss']<=training['initial_validation']+.1
    primary=[(a+b)/2 for a,b in zip(pairs['author_style'],pairs['organization_coherence'])]
    benefit=bool(primary) and statistics.mean(primary)>=protocol['plausible_benefit_threshold']
    regression=(aggregates['pilot']['mean_repetition']>aggregates['unchanged_base']['mean_repetition']+.05 or aggregates['pilot']['short_outputs']>aggregates['unchanged_base']['short_outputs']+1)
    if not invalid:
        regression=regression or any(aggregates['pilot']['judge_means'][d]<aggregates['unchanged_base']['judge_means'][d]-.25 for d in ['factual_support','instruction_adherence'])
    result={'status':'COMPLETE' if not invalid else 'PROVISIONAL_INVALID_JUDGMENTS','n_families':len(suite),'invalid_judgments':invalid,'aggregates':aggregates,'paired_intervals':{d:paired_ci(values) for d,values in pairs.items()},'primary_exploratory':paired_ci(primary),'validation_stable':stable,'plausible_quality_benefit':benefit,'major_deterministic_regression':regression,'recommend_scaling':stable and benefit and not regression and not invalid,'limitations':['8 families/one generation seed; exploratory uncalibrated LLM judgments, not confirmatory statistical significance.','Factual support is against incomplete frozen source evidence, not external verification.','Style distance is an uncalibrated surface diagnostic.','No full-corpus training is authorized by a positive recommendation.']}
    dump(R/'metrics/evaluation_status.json',result);dump(R/'metrics/individual_examples.json',examples)
    dump(R/'metrics/learning_curves.json',{'logs':training['logs'],'evaluations':training['evaluations'],'steps':training['steps']})
if __name__=='__main__':main()
