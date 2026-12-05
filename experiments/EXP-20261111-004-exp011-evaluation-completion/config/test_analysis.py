import unittest
from analyze import interval,length_sensitivity
from additional_analysis import anonymous_key

class Tests(unittest.TestCase):
    def test_family_weighting(self):
        rows=[{'family_id':'a','difference':1}]*3+[{'family_id':'b','difference':-1}]
        result=interval(rows,'difference');self.assertEqual(result['paired_mean'],0);self.assertEqual(result['families'],2)
    def test_missing_never_zero(self):self.assertIsNone(interval([],'difference'));self.assertIn('insufficient',length_sensitivity([])['status'])
    def test_bootstrap_reproducible(self):
        rows=[{'family_id':str(x),'difference':x} for x in range(8)];self.assertEqual(interval(rows,'difference'),interval(rows,'difference'))
    def test_key_uses_exact_stored_mapping(self):
        record={'anonymous_key':{'A':'M1','B':'M0'}};self.assertEqual(anonymous_key({},'fixed',record,None),record['anonymous_key'])

if __name__=='__main__':unittest.main(verbosity=2)
