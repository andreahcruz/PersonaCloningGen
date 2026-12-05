import ast,unittest
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
from qualification import Q,obj,verify
from owned_tree import OwnedTree
from pilot_policy import check

class Tests(unittest.TestCase):
    def test_scope(self):
        r={'ram_available_bytes':10*2**30,'gpu_total_mib':16303,'gpu_used_mib':3000,'commit_used_bytes':40,'commit_limit_bytes':100,'disk_free_bytes':6*2**30}
        self.assertFalse(check(r,'generation',True))
        with self.assertRaises(AssertionError):check(r,'judge',True)
    def test_only_owned_matching_identity(self):
        t=OwnedTree.__new__(OwnedTree);t.known={12:1};p=MagicMock();p.create_time.return_value=2
        with patch('owned_tree.psutil.Process',return_value=p):self.assertEqual(t.living(),[]);p.terminate.assert_not_called()
    def test_tree_stops_descendants(self):
        root=MagicMock();root.pid=12;root.create_time.return_value=1;root.is_running.return_value=True
        child=MagicMock();child.pid=13;child.create_time.return_value=2;child.is_running.return_value=True
        root.children.return_value=[child];child.children.return_value=[]
        with patch('owned_tree.psutil.Process',side_effect=lambda pid:{12:root,13:child}[pid]),patch('owned_tree.psutil.wait_procs',return_value=([],[])):
            t=OwnedTree(12);t.stop();root.terminate.assert_called_once();child.terminate.assert_called_once()
    def test_guard_syntax(self):ast.parse((Q/'config/guard_pilot.py').read_text(encoding='utf-8'))
    def test_frozen_base_untouched(self):verify()

if __name__=='__main__':unittest.main(verbosity=2)
