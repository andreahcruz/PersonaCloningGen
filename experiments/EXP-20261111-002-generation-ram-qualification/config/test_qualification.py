import ast,unittest
from qualification import Q,PARENT,obj,verify
from qualification_policy import check
from policy_v2 import check as original_check

class Tests(unittest.TestCase):
    def setUp(self):self.r={'ram_available_bytes':10*2**30,'gpu_total_mib':16303,'gpu_used_mib':4096,'commit_used_bytes':40,'commit_limit_bytes':100,'disk_free_bytes':6*2**30}
    def test_generation_startup10_only(self):
        self.assertFalse(check(self.r,'generation',True));self.assertTrue(original_check(self.r,'generation',True))
        with self.assertRaises(AssertionError):check(self.r,'judge',True)
        self.r['ram_available_bytes']-=1;self.assertTrue(check(self.r,'generation',True))
    def test_runtime_floor(self):
        self.r['ram_available_bytes']=4*2**30;self.assertFalse(check(self.r,'generation'));self.r['ram_available_bytes']-=1;self.assertTrue(check(self.r,'generation'))
    def test_other_floors_unchanged(self):
        for key,value in [('gpu_used_mib',15000),('commit_used_bytes',90),('disk_free_bytes',4*2**30-1)]:
            r={**self.r,key:value};self.assertTrue(check(r,'generation'));self.assertEqual(check(r,'generation'),original_check(r,'generation'))
    def test_disk_startup_reserve(self):
        self.r['disk_free_bytes']=int(4.49*2**30);self.assertTrue(check(self.r,'generation',True))
    def test_no_evaluation_prompt_reuse(self):
        from qualification import read
        suite=read(PARENT/'config/suite.jsonl');prompts=obj(Q/'config/prompts.json');self.assertEqual([x['budget'] for x in prompts],[192,384,1536]);self.assertFalse({x['prompt'] for x in prompts}&{x['prompt'] for x in suite})
    def test_runtime_configuration_preserved(self):
        old=(PARENT/'config/runtime_v2.py').read_text(encoding='utf-8');new=(Q/'config/runtime_qualification.py').read_text(encoding='utf-8');self.assertEqual(new,old.replace('from policy_v2 import check','from qualification_policy import check'))
    def test_no_training(self):
        for name in ['worker.py','runtime_qualification.py']:
            tree=ast.parse((Q/'config'/name).read_text(encoding='utf-8'));self.assertFalse([n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['train','backward','step','save_pretrained']])
    def test_parent_preservation(self):verify()

if __name__=='__main__':unittest.main(verbosity=2)
