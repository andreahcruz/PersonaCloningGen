"""CPU checks of retained evidence, including rejection of this candidate."""
import collections,json,os,sys,unittest
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parents[1];REPO=R.parents[1];sys.path[:0]=[str(REPO),str(R/'config')]
from prepare import read,sha,canonical,spans,derived,sentence_final
from audit import plan
from pilot_contract import verify

class PreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
        from transformers import AutoTokenizer
        cls.docs=read(R/'config/documents.jsonl');cls.rows=read(R/'config/task_pool.jsonl')
        cls.tok=AutoTokenizer.from_pretrained(REPO/'host_finetune/output/lemkin_lora_relabel',local_files_only=True);cls.tok.padding_side='right'
    def test_original_inputs_unchanged(self):
        for p,h in json.loads((R/'raw/input_hashes_before.json').read_text()).items():self.assertEqual(sha(REPO/p),h)
    def test_reconciliation_partition(self):
        ledger=read(R/'raw/length_eligible_ownership.jsonl');excluded=read(R/'raw/exclusions.jsonl')+read(R/'raw/duplicate_exclusions.jsonl')
        admitted={d['id'] for d in self.docs};rejected={d['id'] for d in excluded}
        self.assertEqual(len(ledger),24235);self.assertFalse(admitted&rejected)
        self.assertEqual(admitted|rejected,{d['id'] for d in ledger})
        self.assertEqual(len(excluded),len(rejected))
    def test_original_ownership_and_split_disjointness(self):
        owners=read(REPO/'experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl')[1:]
        mapping=collections.defaultdict(set);groups=collections.defaultdict(set)
        for o in owners:mapping[(o['source_file'],int(o['source_line']))].add((o['split'],o['group_id']))
        for d in self.docs:
            self.assertEqual(mapping[(d['source_file'],d['source_line'])],{(d['split'],d['group_id'])});groups[d['group_id']].add(d['split'])
        self.assertTrue(all(len(v)==1 for v in groups.values()))
    def test_complete_and_derived_source_spans(self):
        sources={name:read(REPO/'data/cleaned'/name) for name in {d['source_file'] for d in self.docs}}
        docs={d['id']:d for d in self.docs}
        for d in self.docs:
            self.assertEqual(d['body'],sources[d['source_file']][d['source_line']-1]['text' if d['source']=='x' else 'content'])
        for row in self.rows:
            d=docs[row['source_document_id']];start,end=row['span'];self.assertEqual(row['output'],d['body'][start:end]);self.assertEqual(row['split'],'train');self.assertEqual(row['group_id'],d['group_id'])
            if row['task'].startswith('complete'):self.assertEqual(row['output'],d['body'])
            else:self.assertTrue(sentence_final(row['output']))
            self.assertFalse(spans(row['instruction'])&spans(row['output']))
    def test_all_48_non_jason_posts_excluded(self):
        ids=set(json.loads((R/'metrics/preparation.json').read_text())['non_jason_linkedin']);self.assertEqual(len(ids),48)
        self.assertFalse(ids&{d['id'] for d in self.docs})
    def test_authorship_gate_rejects_candidate(self):
        findings=read(R/'raw/authorship_gate_findings.jsonl')
        self.assertIn('blog:17',{x['id'] for x in findings})
        gates=json.loads((R/'metrics/gates.json').read_text());self.assertFalse(gates['training_started']);self.assertTrue(gates['status'].startswith('FAIL'))
        self.assertFalse((R/'adapter').exists())
    def test_deterministic_sampling_and_no_early_repeats(self):
        pools,a=plan(self.rows);_,b=plan(list(reversed(self.rows)));self.assertEqual(a,b)
        self.assertEqual(collections.Counter(x['task'] for x in a),{'complete_article':1600,'complete_short':1000,'opening':800,'continuation':600})
        self.assertEqual(collections.Counter(x['source'] for x in a),{'blog':3000,'linkedin':300,'x':700})
        seen=collections.defaultdict(set)
        for x in a:
            k=(x['pool'],x['pool_cycle']);self.assertNotIn(x['row_id'],seen[k]);seen[k].add(x['row_id'])
        for (pool,cycle),values in seen.items():
            if (pool,cycle+1) in seen:self.assertEqual(len(values),len(pools[pool]))
    def test_boundary_limitation_is_reproduced(self):
        body=('This is a complete and sufficiently long sentence. '*9).strip()+'\n'+('This is the rest of a sufficiently long article. '*9).strip()
        self.assertIsNone(derived(body))  # documented blocker, not a desired behavior
    def test_all_canonical_labels_and_eot(self):
        for row in self.rows:
            c=canonical(self.tok,row|{'document_id':row['id']})
            self.assertEqual(c['labels'][:c['start']],[-100]*c['start']);self.assertEqual(c['labels'][c['start']:],c['input_ids'][c['start']:])
            self.assertEqual(c['supervised'],row['supervised_tokens']);self.assertLessEqual(len(c['input_ids']),16384)
    def test_actual_installed_mask_collator(self):
        from datasets import Dataset
        from host_finetune import tokenization_contract as contract
        from host_finetune.llama_chat_format import unsloth_response_markers
        prep,mask=contract.installed_functions()
        samples=[]
        for task in ['complete_article','complete_short','opening','continuation']:
            pool=sorted([x for x in self.rows if x['task']==task],key=lambda x:x['tokens']);samples.extend([pool[0],pool[len(pool)//2],pool[-1]])
        for row in samples:
            expected=canonical(self.tok,row|{'document_id':row['id']})
            ds=Dataset.from_list([{'input_ids':expected['input_ids']}])
            holder=SimpleNamespace(args=SimpleNamespace(max_length=16384,dataset_text_field='text',dataset_num_proc=None,packing=False,padding_free=True),processing_class=self.tok)
            holder.train_dataset=prep(holder,ds,self.tok,holder.args,False,None,'multitask CPU');holder.eval_dataset=holder.train_dataset
            user,assistant=unsloth_response_markers(self.tok);mask(holder,instruction_part=user,response_part=assistant,num_proc=None)
            batch=holder.data_collator([holder.train_dataset[0]]);verify(batch,expected)
            bad={k:v.clone() for k,v in batch.items()};bad['labels'][0,-1]=-100
            with self.assertRaises(AssertionError):verify(bad,expected)
    def test_capacity_refuses_truncation(self):
        with self.assertRaises(AssertionError):canonical(self.tok,self.rows[0],10)

if __name__=='__main__':unittest.main(verbosity=2)
