"""Confirm the frozen EXP-007 candidate and a sample of EOS/EOT labels. No model load."""
import json, os, sys, unittest
from pathlib import Path
R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
OLD = REPO / 'experiments/EXP-20261111-007-multitask-preparation-repair'
sys.path[:0] = [str(REPO), str(R / 'config'), str(OLD / 'config')]
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
from readiness import sha


class ReadinessTests(unittest.TestCase):
    def test_exp007_unchanged_and_ram_is_only_blocker(self):
        saved = json.loads((R / 'raw/exp007_preservation.json').read_text(encoding='utf-8'))
        self.assertEqual({name: sha(OLD / name) for name in saved}, saved)
        report = json.loads((R / 'metrics/readiness.json').read_text(encoding='utf-8'))
        self.assertEqual(report['correctness_blockers'], ['startup_ram'])
        self.assertTrue(report['only_blocker_is_host_ram'])
        self.assertFalse(report['model_loaded'])
        self.assertGreater(report['ram']['shortfall_bytes'], 0)

    def test_sample_eot_and_response_mask(self):
        from transformers import AutoTokenizer
        from pilot_contract import canonical
        pins = json.loads((OLD / 'config/pins.json').read_text(encoding='utf-8'))
        tokenizer = AutoTokenizer.from_pretrained(pins['tokenizer_path'], local_files_only=True)
        tokenizer.model_max_length = 10 ** 9
        rows = [json.loads(line) for line in (OLD / 'config/admitted_task_pool.jsonl').open(encoding='utf-8') if line.strip()]
        eot = tokenizer.convert_tokens_to_ids('<|eot_id|>')
        checked = []
        for task in ['complete_article', 'complete_short', 'opening', 'continuation']:
            row = next(item for item in rows if item['task'] == task)
            result = canonical(tokenizer, row)
            self.assertEqual(result['input_ids'][-1], eot)
            self.assertEqual(result['labels'][-1], eot)
            self.assertEqual(result['labels'][result['start'] - 1], -100)
            self.assertLessEqual(len(result['input_ids']), 16384)
            checked.append({'id': row['id'], 'task': task, 'tokens': len(result['input_ids']), 'eot': True})
        (R / 'raw/eot_sample.json').write_text(json.dumps(checked, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    unittest.main(verbosity=2)
