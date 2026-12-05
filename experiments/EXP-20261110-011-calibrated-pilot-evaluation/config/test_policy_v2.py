import unittest,pickle
from common import frozen
from policy_v2 import check,P
from worker_conflicts import model_worker,gpu_model_workers

class PolicyTests(unittest.TestCase):
    def setUp(self):self.r={'ram_available_bytes':12*2**30,'gpu_total_mib':16303,'gpu_used_mib':2000,'commit_used_bytes':30,'commit_limit_bytes':100,'disk_free_bytes':5*2**30}
    def test_both_workloads(self):
        for w in ['judge','generation']:self.assertEqual(check(self.r,w,True),[])
    def test_ram_boundary(self):
        self.r['ram_available_bytes']-=1;self.assertTrue(check(self.r,'judge',True));self.assertFalse(check(self.r,'judge'))
    def test_runtime_floor(self):
        self.r['ram_available_bytes']=4*2**30;self.assertFalse(check(self.r,'generation'));self.r['ram_available_bytes']-=1;self.assertTrue(check(self.r,'generation'))
    def test_gpu_floor(self):
        self.r['gpu_used_mib']=self.r['gpu_total_mib']-1536;self.assertFalse(check(self.r,'judge'));self.r['gpu_used_mib']+=1;self.assertTrue(check(self.r,'judge'))
    def test_commit_strict(self):
        self.r['commit_used_bytes']=90;self.assertTrue(check(self.r,'judge'))
    def test_disk_reserve(self):
        self.r['disk_free_bytes']=int(4.49*2**30);self.assertTrue(check(self.r,'judge',True));self.assertFalse(check(self.r,'judge'))
    def test_policy_not_training(self):
        with self.assertRaises(AssertionError):check(self.r,'training',True)
    def test_preserved_v1(self):frozen()
    def test_worker_classification(self):
        for name,args in [('ollama.exe',['ollama.exe','serve']),('ollama app.exe',[]),('firefox.exe',[])]:self.assertFalse(model_worker({'name':name,'cmdline':args}))
        for name,args in [('python.exe',[]),('ollama.exe',['ollama.exe','runner']),('llama-server.exe',[])]:self.assertTrue(model_worker({'name':name,'cmdline':args}))
        self.assertEqual(gpu_model_workers('1, C:\\Windows\\explorer.exe\n2, [Insufficient Permissions]'),[])
        self.assertEqual(len(gpu_model_workers('3, C:\\env\\python.exe')),1)

if __name__=='__main__':unittest.main(verbosity=2)
