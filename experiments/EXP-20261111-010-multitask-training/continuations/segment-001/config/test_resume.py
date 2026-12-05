import copy,json,math,os,random,sys,unittest
from pathlib import Path
R=Path(__file__).resolve().parents[1];BASE=R.parents[1];REPO=BASE.parents[1];sys.path[:0]=[str(REPO),str(R/'config')]
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
import numpy as np
import torch
from resume_contract import equal,capture_rng,restore_rng,load_rng,resume_offset,boundary_save_due
from stage import read,DATA
class ResumeTests(unittest.TestCase):
    def test_original_plan_and_offset(self):
        self.assertEqual(resume_offset(50,16,1),800)
        rows=read(BASE/'config/execution_dataset.jsonl');plan=read(DATA/'config/proposed_exposure_plan.jsonl')
        self.assertEqual(len(rows),4016);self.assertEqual(rows[800]['id'],plan[800]['row_id']);self.assertEqual(plan[800]['row_id'],'blog:1309:opening')
        self.assertEqual([x['id'] for x in rows[800:1600]],[x['row_id'] for x in plan[800:1600]])
        env=json.loads((R/'config/environment.json').read_text());old=json.loads((BASE/'config/environment.json').read_text())
        self.assertEqual({k:v for k,v in env.items() if k not in ['ADAPTER_DIR','RESUME_FROM_CHECKPOINT']},{k:v for k,v in old.items() if k not in ['ADAPTER_DIR','RESUME_FROM_CHECKPOINT']})
    def test_rng_preservation(self):
        before=capture_rng(cuda=False);random.random();np.random.rand();torch.rand(4);self.assertFalse(equal(before,capture_rng(cuda=False)))
        restore_rng(before);self.assertTrue(equal(before,capture_rng(cuda=False)))
    def test_actual_checkpoint_state_cpu(self):
        c=BASE/'adapter/checkpoint-50';opt=torch.load(c/'optimizer.pt',map_location='cpu',weights_only=True);sched=torch.load(c/'scheduler.pt',map_location='cpu',weights_only=True)
        self.assertEqual({int(s['step']) for s in opt['state'].values()},{50});self.assertEqual(sched['last_epoch'],50)
        expected=1e-4*.5*(1+math.cos(math.pi*(50-8)/(250-8)))
        self.assertAlmostEqual(sched['_last_lr'][0],expected,places=15)
        self.assertEqual(set(load_rng(c/'rng_state.pth')),{'python','numpy','cpu','cuda'})
        saved=json.loads((c/'trainer_state.json').read_text());self.assertEqual(saved['global_step'],50);self.assertEqual(saved['epoch'],.2)
    def test_synthetic_complete_resume_equivalence(self):
        from accelerate import skip_first_batches
        from transformers import get_cosine_schedule_with_warmup
        def build():
            p=torch.nn.Parameter(torch.tensor([.25,-.5]));o=torch.optim.AdamW([p],lr=1e-4);s=get_cosine_schedule_with_warmup(o,8,250);return p,o,s
        def update(p,o,s,items):
            o.zero_grad()
            for i in items:
                noise=torch.rand(2)+random.random()+float(np.random.rand());loss=((p*noise-i/4000)**2).sum()/16;loss.backward()
            o.step();s.step()
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        p,o,s=build()
        for step in range(50):update(p,o,s,range(step*16,(step+1)*16))
        saved=(p.detach().clone(),copy.deepcopy(o.state_dict()),copy.deepcopy(s.state_dict()),capture_rng(cuda=False))
        update(p,o,s,range(800,816));expected=(p.detach().clone(),copy.deepcopy(o.state_dict()),copy.deepcopy(s.state_dict()),capture_rng(cuda=False))
        p2,o2,s2=build();p2.data.copy_(saved[0]);o2.load_state_dict(saved[1]);s2.load_state_dict(saved[2])
        dl=torch.utils.data.DataLoader(torch.arange(4000),batch_size=1,sampler=torch.utils.data.SequentialSampler(range(4000)))
        it=iter(skip_first_batches(dl,800));batch=[int(next(it)) for _ in range(16)];self.assertEqual(batch,list(range(800,816)))
        restore_rng(saved[3]);self.assertTrue(equal(saved[3],capture_rng(cuda=False)))
        update(p2,o2,s2,batch)
        self.assertTrue(equal(expected,(p2.detach(),o2.state_dict(),s2.state_dict(),capture_rng(cuda=False))))
    def test_boundary_checkpoint_proposal(self):
        self.assertFalse(boundary_save_due(1499,True,False));self.assertFalse(boundary_save_due(1501,False,False));self.assertTrue(boundary_save_due(1501,True,False));self.assertFalse(boundary_save_due(1501,True,True))
    def test_no_cuda_initialization(self):self.assertFalse(torch.cuda.is_initialized())
if __name__=='__main__':unittest.main(verbosity=2)
