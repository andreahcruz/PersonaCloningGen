"""CPU tests for the preparation repair. No model loading."""
import collections, json, os, sys, unittest
from pathlib import Path
R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
sys.path[:0] = [str(REPO), str(R / 'config')]
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
from repair import attribution, boundaries, derive, preserve_hashes, read, sha
from audit import loss_probe


def words(n, stem):
    return ' '.join(f'{stem}{i}' for i in range(n))


class PolicyTests(unittest.TestCase):
    def test_missing_byline_blog_stays_ordinary(self):
        category, rule, evidence = attribution('blog', {'title': 'Retention math', 'content': words(80, 'retention') + '.'})
        self.assertEqual(category, 'ordinary_source_record')
        self.assertEqual(rule, 'user_attested_blog_without_conflicting_marker')
        self.assertEqual(evidence['byline_status'], 'absent')

    def test_known_collaboration_is_excluded_class(self):
        text = 'This is a collaboration with Harry Stebbings, Jason Lemkin and Rory O\'Driscoll about fundraising.'
        category, rule, _ = attribution('blog', {'title': '20VC x SaaStr', 'content': text})
        self.assertEqual((category, rule), ('collaborative_or_mixed', 'explicit_collaboration'))

    def test_explicit_third_party_byline(self):
        category, rule, _ = attribution('blog', {'title': 'Guest', 'content': 'By Amelia Stone\n' + words(40, 'guest') + '.'})
        self.assertEqual((category, rule), ('confirmed_third_party', 'explicit_other_byline'))

    def test_target_byline_is_confirmed(self):
        category, _, evidence = attribution('blog', {'title': 'Pricing', 'content': 'By Jason Lemkin\n' + words(30, 'price') + '.'})
        self.assertIn(category, ('confirmed_target_author', 'target_author_mentions_other'))
        self.assertEqual(evidence['byline_status'], 'target')

    def test_interview_lead_is_uncertain_not_ordinary(self):
        category, rule, _ = attribution('blog', {'title': 'Notes', 'content': 'This interview starts with a recap. ' + words(40, 'note') + '.'})
        self.assertEqual((category, rule), ('uncertain', 'unattributed_recap_or_interview'))

    def test_reply_and_other_social_authors(self):
        reply = attribution('x', {'text': words(20, 'reply') + '.', 'username': 'jasonlk', 'is_reply': True, 'is_repost_or_quote': False})
        other = attribution('linkedin', {'content': words(60, 'post') + '.', 'author': 'Ada Lovelace', 'author_source': 'html'})
        self.assertEqual(reply[0], 'uncertain')
        self.assertEqual(other[0], 'confirmed_third_party')

    def test_single_newline_and_abbreviation_boundaries(self):
        body = ('Alpha ' + words(44, 'alpha') + '.\n' + 'Beta ' + words(44, 'beta') + '.')
        pairs = derive(body)
        self.assertEqual([task for task, _, _ in pairs], ['opening', 'continuation'])
        opening = body[pairs[0][1]:pairs[0][2]]
        continuation = body[pairs[1][1]:pairs[1][2]]
        self.assertTrue(opening.endswith('.'))
        self.assertTrue(continuation.endswith('.'))
        self.assertEqual(opening + '\n' + continuation, body)
        doctor = 'Dr. Smith finished the point later.\nNext sentence starts here.'
        self.assertFalse(any(doctor[:end].endswith('Dr.') for end in boundaries(doctor)))
        decimal = 'Revenue grew 3.14 times this year and then stopped.\nNext sentence starts.'
        self.assertFalse(any(decimal[:end].endswith('3.') for end in boundaries(decimal)))

    def test_loss_probe_is_token_weighted(self):
        result = loss_probe()
        self.assertTrue(result['matches_token_weighted_mean'])
        self.assertFalse(result['matches_example_weighted_mean'])
        self.assertFalse(result.get('model_loaded', False))


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prep = R / 'metrics/preparation.json'
        if not prep.exists():
            raise unittest.SkipTest('preparation has not been run')
        cls.prep = json.loads(prep.read_text(encoding='utf-8'))
        cls.admitted = read(R / 'config/admitted_documents.jsonl')
        cls.rows = read(R / 'config/admitted_task_pool.jsonl')
        cls.ledger = {d['id']: d for d in read(R / 'raw/document_ledger.jsonl')}

    def test_exp006_and_inputs_unchanged(self):
        saved = json.loads((R / 'raw/exp006_preservation.json').read_text(encoding='utf-8'))
        self.assertEqual(preserve_hashes(), saved)
        inputs = json.loads((R / 'raw/input_hashes_before.json').read_text(encoding='utf-8'))
        self.assertEqual({p: sha(REPO / p) for p in inputs}, inputs)

    def test_byline_policy_and_holds(self):
        self.assertEqual(self.prep['blogs_excluded_only_for_missing_byline'], 0)
        self.assertGreater(self.prep['ordinary_source_records_admitted'], 0)
        self.assertNotIn('blog:17', {d['id'] for d in self.admitted})
        self.assertTrue(all(d['authorship'] not in ('uncertain', 'collaborative_or_mixed', 'confirmed_third_party') for d in self.admitted))
        self.assertGreater(self.prep['uncertain_withheld'], 0)

    def test_spans_ownership_and_splits(self):
        docs = {d['id']: d for d in self.admitted}
        families = collections.defaultdict(set)
        for d in self.admitted:
            families[d['group_id']].add(d['split'])
            self.assertNotEqual(d['split'], 'unresolved')
        self.assertTrue(all(len(v) == 1 for v in families.values()))
        for row in self.rows:
            d = docs[row['source_document_id']]
            start, end = row['span']
            self.assertEqual(row['output'], d['body'][start:end])
            self.assertEqual(row['split'], 'train')
            self.assertEqual(d['split'], 'train')
            if row['task'] in ('opening', 'continuation'):
                core = row['output'].rstrip().rstrip('"\u201d\u2019\')]}')
                self.assertIn(core[-1], '.!?')
        proposal = read(R / 'config/validation_proposal.jsonl')
        validation = {d['id'] for d in self.admitted if d['split'] == 'validation'}
        self.assertTrue(all(x['id'] in validation for x in proposal))
        recovered = [d for d in self.ledger.values() if d['ownership_resolution'] == 'deterministic_recovery']
        for d in recovered:
            owners = {tuple(owner) for proof in d['ownership_proof'] for owner in proof['owners']}
            self.assertEqual(owners, {(d['split'], d['group_id'])})

    def test_sample_canonical_masks(self):
        from transformers import AutoTokenizer
        from pilot_contract import canonical, verify
        from datasets import Dataset
        from types import SimpleNamespace
        from host_finetune import tokenization_contract as contract
        from host_finetune.llama_chat_format import unsloth_response_markers
        pins = json.loads((R / 'config/pins.json').read_text(encoding='utf-8'))
        tok = AutoTokenizer.from_pretrained(pins['tokenizer_path'], local_files_only=True)
        tok.padding_side = 'right'
        tok.model_max_length = 10 ** 9
        samples = []
        for task in ['complete_article', 'complete_short', 'opening', 'continuation']:
            pool = sorted([row for row in self.rows if row['task'] == task], key=lambda row: row['tokens'])
            samples.extend([pool[0], pool[len(pool) // 2], pool[-1]])
        prep, mask = contract.installed_functions()
        for row in samples:
            expected = canonical(tok, row)
            self.assertLessEqual(len(expected['input_ids']), 16384)
            self.assertEqual(expected['labels'][expected['start']:], expected['input_ids'][expected['start']:])
            holder = SimpleNamespace(args=SimpleNamespace(max_length=16384, dataset_text_field='text', dataset_num_proc=None, packing=False, padding_free=True), processing_class=tok)
            holder.train_dataset = prep(holder, Dataset.from_list([{'input_ids': expected['input_ids']}]), tok, holder.args, False, None, 'repair CPU')
            holder.eval_dataset = holder.train_dataset
            user, assistant = unsloth_response_markers(tok)
            mask(holder, instruction_part=user, response_part=assistant, num_proc=None)
            verify(holder.data_collator([holder.train_dataset[0]]), expected)
        blog17 = self.ledger['blog:17']
        self.assertEqual(blog17['authorship'], 'collaborative_or_mixed')
        self.assertNotEqual(blog17['disposition'], 'admitted')


if __name__ == '__main__':
    unittest.main(verbosity=2)
