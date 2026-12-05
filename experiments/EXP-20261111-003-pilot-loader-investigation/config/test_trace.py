import unittest,sys
from cpu_trace import R,Q,S,Parameter,run_metadata_fixture,obj
sys.path.insert(0,str(Q/'config'))
from qualification import verify

class Tests(unittest.TestCase):
    def test_full_parameter_warmup_can_be_model_sized(self):
        result=run_metadata_fixture({'base.weight':Parameter([3*2**30],2*3*2**30),'adapter.weight':Parameter([40*2**20],80*2**20)})
        self.assertGreater(result['mock_temporary_allocation_bytes'],5*2**30)
    def test_small_adapter_warmup_not_six_gib(self):
        result=run_metadata_fixture({'adapter.weight':Parameter([40*2**20],80*2**20)});self.assertEqual(result['mock_temporary_allocation_bytes'],0)
    def test_installed_path_includes_base_parameters(self):
        source=(S/'transformers/integrations/peft.py').read_text(encoding='utf-8');self.assertIn('expected_keys=[n for n, _ in self.named_parameters()]',source)
    def test_no_torch_imported(self):self.assertNotIn('torch',sys.modules)
    def test_historical_guards_unchanged(self):verify()

if __name__=='__main__':unittest.main(verbosity=2)
