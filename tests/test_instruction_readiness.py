import ast, contextlib, sys, types
from pathlib import Path
from host_finetune.best_metric_checkpoints import BestMetricCheckpointCallback

def test_medium_loss_disables_gradients_and_uses_precision_context(monkeypatch):
    state={"grad":True,"precision":False}
    @contextlib.contextmanager
    def no_grad():
        old=state["grad"];state["grad"]=False
        try:yield
        finally:state["grad"]=old
    @contextlib.contextmanager
    def precision():
        state["precision"]=True
        try:yield
        finally:state["precision"]=False
    monkeypatch.setitem(sys.modules,"torch",types.SimpleNamespace(no_grad=no_grad))
    class Data:
        column_names=["input_ids"]
        def __len__(self):return 1
        def select(self,ids):return self
    def compute(model,batch):
        assert not state["grad"] and state["precision"]
        return types.SimpleNamespace(detach=lambda:1.25)
    trainer=types.SimpleNamespace(eval_dataset=Data(),model=types.SimpleNamespace(eval=lambda:None),get_eval_dataloader=lambda ds:[{"input_ids":types.SimpleNamespace(shape=[1,3])}],_prepare_inputs=lambda x:x,compute_loss=compute,compute_loss_context_manager=precision)
    cb=BestMetricCheckpointCallback(Path("unused"),None,None,["blog"]);cb.trainer=trainer
    assert cb._medium_losses()=={"eval_loss_blog":1.25}
    assert state=={"grad":True,"precision":False}

def test_trainer_pin_and_eval_batch_wiring_without_gpu_imports():
    source=Path("host_finetune/finetune.py").read_text(encoding="utf8")
    ast.parse(source)
    assert source.count('revision=os.environ.get("HF_MODEL_REVISION") or None')==2
    assert '"per_device_eval_batch_size": int(os.environ.get("EVAL_BATCH_SIZE", "8"))' in source
    assert 'os.environ["FINETUNE_TOKENIZER_PATH"], local_files_only=True' in source
