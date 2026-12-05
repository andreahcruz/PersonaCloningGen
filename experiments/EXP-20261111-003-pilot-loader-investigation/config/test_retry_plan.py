import ast,unittest
from retry_context import R,Q,obj,verify

def calls(path,method):
    return [ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(path.read_text(encoding='utf-8'))) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr==method]

class Tests(unittest.TestCase):
    def test_model_calls_unchanged(self):
        for name in ['from_pretrained','load_adapter','set_adapter','for_inference']:
            self.assertEqual(calls(Q/'config/runtime_pilot.py',name),calls(R/'config/runtime_retry.py',name))
    def test_generation_arguments_unchanged(self):self.assertEqual(calls(Q/'config/worker_pilot.py','generate'),calls(R/'config/worker_retry.py','generate'))
    def test_single_existing_case_only(self):
        source=(R/'config/worker_retry.py').read_text(encoding='utf-8');self.assertIn("if case['id']=='resource_short'",source);case=next(x for x in obj(Q/'config/prompts.json') if x['id']=='resource_short');self.assertEqual(case['budget'],192);self.assertEqual(case['seed'],298)
    def test_guard_uses_existing_tree_and_limits(self):
        source=(R/'config/guard_retry.py').read_text(encoding='utf-8');ast.parse(source);self.assertIn('from owned_tree import OwnedTree',source);self.assertIn('from pilot_policy import check,P',source);self.assertIn('tree.stop();break',source);self.assertIn('1536+512',source)
    def test_no_training_or_warmup_patch(self):
        for name in ['runtime_retry.py','worker_retry.py']:
            source=(R/'config'/name).read_text(encoding='utf-8');tree=ast.parse(source)
            self.assertNotIn('caching_allocator_warmup',source)
            self.assertFalse([n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['train','backward','step','merge_and_unload']])
    def test_old_tree_identity(self):verify()

if __name__=='__main__':unittest.main(verbosity=2)
