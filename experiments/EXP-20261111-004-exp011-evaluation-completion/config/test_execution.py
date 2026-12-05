import ast,copy,unittest
from execution import E,V,PARENT,obj,read,cell_path,verify
from generation import validate_cell

class Tests(unittest.TestCase):
    def cell(self):return obj(next((PARENT/'raw/generations/fixed/M1').glob('*.json')))
    def test_existing_base(self):
        for p in (PARENT/'raw/generations/fixed/M1').glob('*.json'):validate_cell(obj(p))
    def test_bad_key_and_token_integrity(self):
        c=self.cell();c['seed']+=1
        with self.assertRaises(AssertionError):validate_cell(c)
        c=self.cell();c['output_ids']=c['output_ids'][:-1]
        with self.assertRaises(AssertionError):validate_cell(c)
    def test_cap_label(self):
        c=self.cell();c['cap_terminated']=not c['cap_terminated']
        with self.assertRaises(AssertionError):validate_cell(c)
    def test_initial_pending_counts(self):
        cases=read(PARENT/'config/suite.jsonl');counts={a:sum(c[m+'_budget'] is not None and not cell_path(m,a,c['id']).exists() for c in cases for m in ['fixed','completion']) for a in ['M0','M1']}
        self.assertEqual(counts,{'M0':60,'M1':12})
    def test_existing_limits_and_tree(self):
        source=(E/'config/guard.py').read_text(encoding='utf-8');ast.parse(source);self.assertIn('from policy_v2 import check,P',source);self.assertIn('tree.stop();break',source);self.assertIn('1536+512',source)
    def test_frozen_inputs(self):verify()

if __name__=='__main__':unittest.main(verbosity=2)
