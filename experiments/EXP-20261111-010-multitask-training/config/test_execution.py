import collections,json,os,sys,unittest
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parents[1];REPO=R.parents[1];sys.path[:0]=[str(REPO),str(R/'config')]
from stage import read,DATA
from pilot_contract import canonical,verify
class ExecutionTests(unittest.TestCase):
    def test_exact_frozen_plan_and_validation(self):
        rows=read(R/'config/execution_dataset.jsonl');pool={r['id']:r for r in read(DATA/'config/admitted_task_pool.jsonl')};plan=read(DATA/'config/proposed_exposure_plan.jsonl')
        self.assertEqual(rows[:4000],[pool[x['row_id']] for x in plan]);self.assertEqual(len(rows),4016)
        val=read(DATA/'config/validation_proposal.jsonl');self.assertEqual([x['source_document_id'] for x in rows[4000:]],[x['id'] for x in val])
        self.assertFalse({x['group_id'] for x in rows[:4000]}&{x['group_id'] for x in rows[4000:]})
    def test_configuration(self):
        env=json.loads((R/'config/environment.json').read_text());self.assertEqual(env['MAX_STEPS'],'250');self.assertEqual(env['EVAL_STEPS'],'50');self.assertEqual(env['SAVE_TOTAL_LIMIT'],'3');self.assertEqual(env['RESUME_FROM_CHECKPOINT'],'');self.assertEqual(env['GRAD_ACCUM'],'16')
        p=json.loads((R/'config/run_protocol.json').read_text());self.assertEqual(p['max_runtime_seconds'],1800)
    def test_actual_masking_and_sequential_sampling(self):
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
        import torch
        from datasets import Dataset
        from transformers import AutoTokenizer
        from host_finetune import tokenization_contract as contract
        from host_finetune.llama_chat_format import unsloth_response_markers
        tok=AutoTokenizer.from_pretrained(REPO/'host_finetune/output/lemkin_lora_relabel',local_files_only=True)
        tok.padding_side='right';rows=read(R/'config/execution_dataset.jsonl')
        prep,mask=contract.installed_functions()
        samples=[]
        for task in ['complete_article','complete_short','opening','continuation','validation']:
            rs=sorted([r for r in rows if r['task']==task],key=lambda r:r['tokens']);samples.extend([rs[0],rs[-1]])
        for row in samples:
            c=canonical(tok,row);ds=Dataset.from_list([{'input_ids':c['input_ids']}]);holder=SimpleNamespace(args=SimpleNamespace(max_length=16384,dataset_text_field='text',dataset_num_proc=None,packing=False,padding_free=True),processing_class=tok)
            holder.train_dataset=prep(holder,ds,tok,holder.args,False,None,'execution CPU');holder.eval_dataset=holder.train_dataset
            user,assistant=unsloth_response_markers(tok);mask(holder,instruction_part=user,response_part=assistant,num_proc=None);verify(holder.data_collator([holder.train_dataset[0]]),c)
        self.assertEqual(list(torch.utils.data.SequentialSampler(rows[:4000])),list(range(4000)))
        self.assertFalse(torch.cuda.is_initialized())
    def test_installed_accumulation_denominator_and_gradient(self):
        import inspect,torch
        from host_finetune.tokenization_contract import extract,SITE
        ns={'torch':torch,'inspect':inspect,'ALLOWED_NUM_ITEMS_IN_BATCH':{},'UNSLOTH_ENABLE_LOGGING':False,'mark_static':torch._dynamo.mark_static,'mark_dynamic':torch._dynamo.mark_dynamic}
        fn=extract(SITE/'unsloth_zoo/loss_utils.py','_unsloth_get_batch_samples',ns)
        class SyntheticForCausalLM:
            def forward(self,labels=None,**kwargs):pass
        holder=SimpleNamespace(model=SyntheticForCausalLM(),args=SimpleNamespace(average_tokens_across_devices=False,n_gpu=1))
        batches=[{'labels':torch.tensor([[-100,0]])},{'labels':torch.tensor([[-100,0,0,0,0]])}]
        _,n=fn(holder,iter(batches),16,torch.device('cpu'));self.assertEqual(int(n),5)
        from transformers.loss.loss_utils import ForCausalLMLoss
        a=torch.randn(1,3,requires_grad=True);b=torch.randn(4,3,requires_grad=True)
        loss=ForCausalLMLoss(a,None,3,n,shift_labels=torch.zeros(1,dtype=torch.long))+ForCausalLMLoss(b,None,3,n,shift_labels=torch.zeros(4,dtype=torch.long))
        ga,gb=torch.autograd.grad(loss,[a,b]);cat=torch.cat([a.detach(),b.detach()]).requires_grad_();ref=torch.nn.functional.cross_entropy(cat,torch.zeros(5,dtype=torch.long));gr,=torch.autograd.grad(ref,cat)
        self.assertTrue(torch.allclose(torch.cat([ga,gb]),gr));self.assertFalse(torch.cuda.is_initialized())
    def test_two_increases_rule(self):
        def stop(losses):
            streak=0;prior=None
            for x in losses:
                streak=streak+1 if prior is not None and x>prior else 0;prior=x
                if streak>=2:return True
            return False
        self.assertTrue(stop([2,2.1,2.2]));self.assertFalse(stop([2,2,2.1]));self.assertFalse(stop([2,2.1,2,2.1]))
if __name__=='__main__':unittest.main(verbosity=2)
