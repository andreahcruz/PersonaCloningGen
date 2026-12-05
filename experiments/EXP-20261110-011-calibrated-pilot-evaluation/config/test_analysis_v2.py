import unittest
from analyze_v2 import interval,features,length_sensitivity

class AnalysisTests(unittest.TestCase):
    def test_family_not_cell_weight(self):
        rows=[{'family_id':'a','d':1}]*3+[{'family_id':'b','d':-1}]
        self.assertEqual(interval(rows,'d')['paired_mean'],0)
        self.assertEqual(interval(rows,'d')['families'],2)
    def test_no_scores_no_invention(self):
        self.assertIsNone(interval([],'d'));self.assertIn('insufficient',length_sensitivity([])['status'])
    def test_cap_and_terminal_separate(self):
        c={'text':'one two three four one two three four','output_tokens':9,'cap_terminated':True,'ended_on_eot':False,'ended_on_eos':False,'seconds':1}
        f=features(c,{'min_words':1,'max_words':10});self.assertEqual(f['cap'],1);self.assertEqual(f['terminal'],0);self.assertGreater(f['repeated_4gram_fraction'],0)
    def test_reproducible(self):
        rows=[{'family_id':str(i),'d':i} for i in range(8)]
        self.assertEqual(interval(rows,'d'),interval(rows,'d'))

if __name__=='__main__':unittest.main(verbosity=2)
