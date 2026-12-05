import json,unicodedata,re,statistics
import numpy as np
from common import R,REPO,obj,read,dump
def main():
    old=REPO/'experiments/EXP-20261110-010-full-document-pilot';suite={x['id']:x for x in read(old/'config/evaluation_suite.jsonl')};ex=obj(old/'metrics/individual_examples.json');failures=[]
    def normal(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
    for p in (old/'raw/judgments').glob('*.json'):
        j=obj(p)
        if j['status']=='invalid':
            case=next(x for x in ex if x['id']==j['id']);attempts=[]
            for a in j['attempts']:
                parsed=json.loads(a['response']['message']['content']);bad=[]
                for side,arm in j['anonymous_key'].items():
                    text=case['candidates'][arm]['text']
                    for quote in parsed[side]['unsupported_spans']:
                        if quote not in text:bad.append({'side':side,'quote':quote,'still_missing_after_nfkc_whitespace_case_normalization':normal(quote) not in normal(text)})
                attempts.append({'failure':a['error'],'bad_evidence_quotes':bad})
            failures.append({'id':j['id'],'attempts':attempts})
    associations={}
    for arm in ['unchanged_base','pilot']:
        valid=[e['candidates'][arm] for e in ex if e['candidates'][arm]['judge']]
        associations[arm]={dim:float(np.corrcoef([c['words'] for c in valid],[c['judge'][dim] for c in valid])[0,1]) for dim in ['author_style','organization_coherence']}
    result={'historical_results_modified':False,'invalid_pair_failure':failures,'style_topic_independence':{'confirmed':'A single combined prompt judged voice against same-topic reference and scored style, relevance and facts together. Explanations explicitly praised reference content similarity.','not_established':'No counterbalanced topic-only or length-only controls; independence cannot be inferred.'},'length_bias':{'word_score_correlations_n7':associations,'interpretation':'Descriptive and confounded, not a causal bias estimate. Longer responses and cap termination differ; no stop flags were supplied to the historical judge.'},'facts_consistency':{'confirmed_counterexample':'Base LinkedIn was scored factual_support5 although its Dropbox biography claim was absent from reference. New primary evidence explicitly names Adobe as EchoSign acquirer.','interpretation':'Old ordinal factual-support means are not independently verified factual accuracy.'},'stopping':{'recorded':'output tokens, merged EOT_or_EOS versus token_limit','missing':'raw token IDs and distinct EOT/EOS identity; cannot reconstruct exactly after skip-special decoding'},'blinding':{'judge':'Anonymous A/B order, no arm labels in judge payload; ordinary candidate text preserved','operator':'Not blinded; prose can reveal stylistic cues, so identity concealment is not absolute'},'generation_reference_isolation':{'confirmed':'Old generate() encodes prompt only; references used by judge, not passed to model.generate','scope':'Code/data audit, not an independent inference replay'},'new_design':'Independent channels, topic-disjoint style anchors, explicit censor flags, claim-ID evidence labels, calibration gates and token-ID stopping audit'}
    dump(R/'metrics/reliability_audit.json',result)
if __name__=='__main__':main()
