"""Focused CPU checks for this pilot's corpus, collation, leakage and evaluator."""
import ast,collections,hashlib,json,os,sys,tempfile,unittest
from pathlib import Path
R=Path(__file__).resolve().parents[1];REPO=R.parents[1];sys.path[:0]=[str(REPO),str(R/'config')]
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from transformers import AutoTokenizer
from datasets import Dataset
from types import SimpleNamespace
import torch
from pilot_contract import canonical,verify
from pilot_worker import frozen,read
from prepare import read as physical_read
from eval_worker import parse_scores,DIMENSIONS,atomic
from host_finetune import tokenization_contract as contract
from host_finetune.llama_chat_format import training_text_from_row,unsloth_response_markers
from integration import tokenize_dataset

class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
        cls.rows=read(R/'config/dataset.jsonl');cls.owners=read(R/'config/splits.jsonl')[1:]
        cls.tok=AutoTokenizer.from_pretrained(REPO/'host_finetune/output/lemkin_lora_relabel',local_files_only=True);cls.tok.padding_side='right'
    def test_frozen_hashes(self):frozen()
    def test_whole_targets_and_authorship_provenance(self):
        source={name:read(REPO/'data/cleaned'/name) for name in {r['source_file'] for r in self.rows}}
        for row in self.rows:
            original=source[row['source_file']][row['source_line']-1]
            self.assertEqual(row['output'],original['text' if row['source']=='x' else 'content'])
            self.assertEqual(row['sft_role'],'unchanged')
            if row['source']=='linkedin':self.assertEqual(original['author'],'Jason M. Lemkin')
            if row['source']=='x':self.assertEqual(original['username'],'jasonlk');self.assertFalse(original['is_reply']);self.assertFalse(original['is_repost_or_quote'])
    def test_ownership_and_no_duplicates(self):
        self.assertEqual(len(self.rows),420);self.assertEqual(collections.Counter(o['split'] for o in self.owners),{'train':384,'validation':24,'test':12})
        self.assertEqual(len({o['group_id'] for o in self.owners}),420)
        prior=read(REPO/'experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl')[1:]
        mapping=collections.defaultdict(set)
        for o in prior:mapping[(o['source_file'],o['source_line'])].add((o['split'],o['group_id']))
        for row,o in zip(self.rows,self.owners):self.assertEqual(mapping[(row['source_file'],row['source_line'])],{(o['split'],o['group_id'])})
        hv=HashingVectorizer(n_features=2**18,alternate_sign=False,ngram_range=(3,3),binary=True,norm='l2',dtype=np.float32)
        x=hv.transform(row['output'] for row in self.rows);sim=(x@x.T).toarray();np.fill_diagonal(sim,0);self.assertLess(float(sim.max()),.80)
    def test_all_canonical_target_coverage(self):
        for row in self.rows:
            c=canonical(self.tok,row);self.assertEqual(c['labels'][:c['start']],[-100]*c['start']);self.assertEqual(c['labels'][c['start']:],c['input_ids'][c['start']:])
            self.assertLessEqual(len(c['input_ids']),16384)
    def test_actual_installed_prepare_mask_and_collator(self):
        selected=sorted(self.rows,key=lambda r:len(r['output']))
        samples=selected[:2]+selected[len(selected)//2:len(selected)//2+2]+selected[-2:]
        prepare,mask=contract.installed_functions()
        for row in samples:
            expected=canonical(self.tok,row)
            text=training_text_from_row(self.tok,row['instruction'],row['input'],row['output'])
            ds=tokenize_dataset(Dataset.from_list([{'text':text}]),self.tok,16384)
            holder=SimpleNamespace(args=SimpleNamespace(max_length=16384,dataset_text_field='text',dataset_num_proc=None,packing=False,padding_free=True),processing_class=self.tok)
            holder.train_dataset=prepare(holder,ds,self.tok,holder.args,False,None,'pilot CPU');holder.eval_dataset=holder.train_dataset
            user,assistant=unsloth_response_markers(self.tok);mask(holder,instruction_part=user,response_part=assistant,num_proc=None)
            batch=holder.data_collator([holder.train_dataset[0]]);verify(batch,expected)
            bad={k:v.clone() for k,v in batch.items()};bad['labels'][0,expected['start']]=-100
            with self.assertRaises(AssertionError):verify(bad,expected)
    def test_capacity_guard(self):
        with self.assertRaises(AssertionError):canonical(self.tok,self.rows[0],10)
    def test_unicode_jsonl_physical_lines(self):
        with tempfile.TemporaryDirectory(dir=R/'raw') as folder:
            p=Path(folder)/'x.jsonl';p.write_text(json.dumps({'text':'one\u2028two'},ensure_ascii=False)+'\n',encoding='utf-8');self.assertEqual(physical_read(p),[{'text':'one\u2028two'}])
    def test_eval_is_held_out_and_one_seed(self):
        suite=read(R/'config/evaluation_suite.jsonl');test_ids={r['document_id'] for r,o in zip(self.rows,self.owners) if o['split']=='test'}
        self.assertEqual(len(suite),8);self.assertTrue({p['id'] for p in suite}<=test_ids)
        self.assertEqual(len({p['group_id'] for p in suite}),8);self.assertTrue(all(p['seed']==42 for p in suite))
    def test_judge_schema_and_quote_validation(self):
        scores={s:{**{d:3 for d in DIMENSIONS},'unsupported_spans':[],'explanation':'test'} for s in 'AB'}
        self.assertEqual(parse_scores(scores,{'A':'alpha','B':'beta'}),scores)
        scores['A']['unsupported_spans']=['invented quote']
        with self.assertRaises(ValueError):parse_scores(scores,{'A':'alpha','B':'beta'})
        scores['A']['unsupported_spans']=[];scores['A']['author_style']=True
        with self.assertRaises(ValueError):parse_scores(scores,{'A':'alpha','B':'beta'})
    def test_atomic_cell_does_not_overwrite(self):
        with tempfile.TemporaryDirectory(dir=R/'raw') as folder:
            p=Path(folder)/'cell.json';atomic(p,{'a':1})
            with self.assertRaises(AssertionError):atomic(p,{'a':2})
            self.assertEqual(json.loads(p.read_text()),{'a':1})
    def test_worker_syntax_and_no_local_config_subclass(self):
        for p in (R/'config').glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
        self.assertNotIn('class CheckpointConfig', (R/'config/pilot_worker.py').read_text())
    @classmethod
    def tearDownClass(cls):assert not torch.cuda.is_initialized() and 'unsloth' not in sys.modules

if __name__=='__main__':unittest.main(verbosity=2)
