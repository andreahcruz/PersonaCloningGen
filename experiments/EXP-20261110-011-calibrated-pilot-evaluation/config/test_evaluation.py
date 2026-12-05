import ast,collections,json,sys,unittest
from common import R,REPO,obj,read,frozen
from judge_contract import validate,claims
class Tests(unittest.TestCase):
    def test_frozen(self):frozen()
    def test_unique_unused_test_families(self):
        suite=read(R/'config/suite.jsonl');self.assertEqual(len(suite),48);self.assertEqual(len({x['group_id'] for x in suite}),48);self.assertEqual(len({x['prompt'] for x in suite}),48)
        old={x['group_id'] for x in read(REPO/'experiments/EXP-20261110-010-full-document-pilot/config/splits.jsonl')[1:]}
        self.assertTrue(all(x['split']=='test' and x['group_id'] not in old for x in suite))
        self.assertEqual(set(collections.Counter(x['category'] for x in suite).values()),{8})
    def test_style_anchor_isolation(self):
        suite=read(R/'config/suite.jsonl');anchors=obj(R/'config/style_anchors.json')
        self.assertFalse({x['group_id'] for x in suite}&{x['group_id'] for x in anchors})
        for c in suite:self.assertGreaterEqual(len([a for a in anchors if a['source']==c['style_medium'] and a['topic']!=c['topic']]),2)
    def test_budgets_and_seed_protocol(self):
        suite=read(R/'config/suite.jsonl');self.assertEqual(sum(c['completion_budget'] is not None for c in suite),12)
        self.assertEqual(len({c['seed'] for c in suite}),48)
        for c in suite:
            if c['completion_budget']:self.assertGreater(c['completion_budget'],c['fixed_budget'])
    def test_complete_refs_whole(self):
        sources={name:read(REPO/'data/cleaned'/name) for name in {c['source_file'] for c in read(R/'config/suite.jsonl')}}
        for c in read(R/'config/suite.jsonl'):
            src=sources[c['source_file']][c['source_line']-1];self.assertEqual(c['reference_text'],src['text' if c['source']=='x' else 'content'])
    def test_facts_strict_coverage_and_unknown_evidence(self):
        p={'claims':[{'id':'A_c1','text':'I met a CEO.'}],'evidence':[{'id':'E1','text':'some unrelated fact'}]}
        v={'claims':[{'id':'A_c1','label':'unverifiable','evidence_ids':[],'reason':'absent'}]};self.assertEqual(validate('facts',v,p),v)
        v['claims'][0]['label']='contradicted'
        with self.assertRaises(AssertionError):validate('facts',v,p)
        v['claims'][0]['evidence_ids']=['fabricated']
        with self.assertRaises(AssertionError):validate('facts',v,p)
    def test_missing_duplicate_claims_rejected(self):
        with self.assertRaises(AssertionError):validate('facts',{'claims':[]},{'claims':[{'id':'A_c1'}],'evidence':[]})
    def test_censor_not_intrinsic_score(self):
        p={'candidates':{'A':{'cap_terminated':True},'B':{'cap_terminated':False}}}
        v={s:{'coherence':4,'topic_relevance':4,'instruction_adherence':4,'ending':'censored' if s=='A' else 'natural_complete','observations':'visible content'} for s in 'AB'}
        validate('quality',v,p);v['A']['ending']='incomplete'
        with self.assertRaises(AssertionError):validate('quality',v,p)
    def test_boolean_scores_rejected(self):
        v={s:{'author_style':True,'observations':'x'} for s in 'AB'}
        with self.assertRaises(AssertionError):validate('style',v,{})
    def test_claim_ids_are_source_substrings(self):
        text='Last week I met a founder. We raised $4 million. I think teams should talk to customers.'
        c=claims(text,'A');self.assertTrue(c);self.assertEqual(len({x['id'] for x in c}),len(c));self.assertTrue(all(x['text'] in text for x in c))
    def test_no_training_entry(self):
        for filename in ['runtime.py','generate.py']:
            tree=ast.parse((R/'config'/filename).read_text(encoding='utf-8'))
            self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['train','backward','step'] for n in ast.walk(tree)))
if __name__=='__main__':unittest.main(verbosity=2)
