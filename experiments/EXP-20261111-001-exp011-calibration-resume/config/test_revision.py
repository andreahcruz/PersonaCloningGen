import ast,copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import continuation as ctx
from continuation import V,PARENT,obj,read,cell_path,verify
from judge_contract_v2 import schema,QUALITY,FACTS,validate
from policy_v2 import check
from telemetry_v3 import process_memory

class RevisionTests(unittest.TestCase):
    def payload(self):return {'candidates':{'A':{'cap_terminated':True},'B':{'cap_terminated':False}}}
    def value(self):return {s:{'coherence':3,'topic_relevance':3,'instruction_adherence':3,'ending':'censored' if s=='A' else 'natural_complete','observations':'test'} for s in 'AB'}
    def test_explicit_schema(self):
        s=schema('quality',self.payload());self.assertEqual(s['properties']['A']['properties']['ending']['enum'],['censored']);self.assertNotIn('censored',s['properties']['B']['properties']['ending']['enum']);self.assertNotIn('"..."',QUALITY)
    def test_valid_roundtrip(self):self.assertEqual(validate('quality',json.loads(json.dumps(self.value())),self.payload()),self.value())
    def test_placeholder_still_rejected(self):
        v=self.value();v['B']['ending']='...'
        with self.assertRaises(AssertionError):validate('quality',v,self.payload())
    def test_wrong_censor_rejected(self):
        v=self.value();v['A']['ending']='natural_complete'
        with self.assertRaises(AssertionError):validate('quality',v,self.payload())
    def test_noninteger_scores_rejected(self):
        v=self.value();v['A']['coherence']=True
        with self.assertRaises(AssertionError):validate('quality',v,self.payload())
    def test_all_old_controls_unchanged(self):
        old=obj(PARENT/'config/calibration.json');new=obj(V/'config/calibration_v2.json')
        for a,b in zip(old,new):
            for key in ['id','component','payload','expect']:self.assertEqual(a[key],b[key])
        self.assertEqual(len(new),24)
    def test_fact_classes_and_evidence(self):
        p={'claims':[{'id':'A_c1','text':'Ask customers.'}],'evidence':[{'id':'E1','text':'Evidence'}]}
        for label in ['supported','contradicted','unverifiable','not_applicable']:
            v={'claims':[{'id':'A_c1','label':label,'evidence_ids':['E1'] if label in ['supported','contradicted'] else [],'reason':'test'}]};self.assertEqual(validate('facts',v,p),v)
        v['claims'][0]['label']='contradicted'
        with self.assertRaises(AssertionError):validate('facts',v,p)
        self.assertIn('imperative',FACTS.lower())
    def test_old_base_is_reused(self):
        cases=read(PARENT/'config/suite.jsonl');self.assertEqual(len(cases),48)
        for case in cases:self.assertEqual(cell_path('fixed','M1',case['id']).parent,PARENT/'raw/generations/fixed/M1')
    def test_duplicate_namespace_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            old=Path(directory)/'old';new=Path(directory)/'new'
            for r in [old,new]:
                p=r/'raw/generations/fixed/M0/c.json';p.parent.mkdir(parents=True);p.write_text('{}')
            with patch.object(ctx,'PARENT',old),patch.object(ctx,'V',new):
                with self.assertRaises(AssertionError):ctx.cell_path('fixed','M0','c')
    def test_generation_arguments_unchanged(self):
        def calls(path):
            return [ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(path.read_text(encoding='utf-8'))) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='generate']
        self.assertEqual(calls(PARENT/'config/generate_v2.py'),calls(V/'config/generation_v3.py'))
    def test_resource_gates_unchanged(self):
        r={'ram_available_bytes':12*2**30,'gpu_total_mib':16303,'gpu_used_mib':2000,'commit_used_bytes':89,'commit_limit_bytes':100,'disk_free_bytes':5*2**30}
        self.assertFalse(check(r,'judge',True));r['ram_available_bytes']-=1;self.assertTrue(check(r,'judge',True));r['ram_available_bytes']=4*2**30-1;self.assertTrue(check(r,'judge'));r['ram_available_bytes']=12*2**30;r['commit_used_bytes']=90;self.assertTrue(check(r,'judge'))
    def test_memory_field_meanings(self):
        m=SimpleNamespace(rss=20,private=30,pagefile=30,vms=100)
        p=SimpleNamespace(memory_info=lambda:m,name=lambda:'model.exe',create_time=lambda:1)
        with patch('telemetry_v3.psutil.Process',return_value=p):
            v=process_memory(123);self.assertEqual(v['working_set_bytes'],20);self.assertEqual(v['private_commit_bytes'],30)
    def test_historical_preservation(self):verify()
    def test_no_training_calls(self):
        for name in ['generation_v3.py','judge_v2.py','guard_v3.py']:
            tree=ast.parse((V/'config'/name).read_text(encoding='utf-8'))
            self.assertFalse([n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['train','backward','step','save_pretrained']])

if __name__=='__main__':unittest.main(verbosity=2)
