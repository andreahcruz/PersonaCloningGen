"""Fresh 250-step token-mean worker. Same 4,000 rows, article-first then one-step rotation."""
import hashlib, importlib.util, inspect, json, math, os, shutil, sys, time, traceback
from pathlib import Path

R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
SEG = REPO / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/config"
PARENT = REPO / "experiments/EXP-20261111-010-multitask-training/config"
PLAN = REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/proposed_exposure_plan.jsonl"
CONTROL = PARENT / "execution_dataset.jsonl"
PLAN_SHA = "0d15f7ff20d5adb1f41fe51a731e12100d0d9d13091da42856a90dab475f2d17"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SEG))
sys.path.insert(0, str(R / "config"))

from checkpoint_policy import flags, restore_training
from checkpoint_save import (
    assert_adapter_configs_equivalent,
    canonicalize_adapter_config,
    quarantine_checkpoint,
    reject_identity_change,
    retain_verified,
    save_without_mutating_args,
)
from integration import tokenize_dataset
from pilot_contract import canonical, verify
from resources import checkpoint_reserve, dump, resources, sha
from resume_contract import capture_rng, equal, load_rng, normalize_rng, restore_rng
from serialization_contract import install_policy, round_trip, verify_saved_args
from host_finetune.sqrt_length_loss import accumulation_divisor_applied
import schedule


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def latest_verified():
    found = []
    adapter = R / "adapter"
    if not adapter.is_dir():
        return None
    for path in adapter.glob("checkpoint-*"):
        if (path / "continuation_state.json").is_file() and (path / "adapter_model.safetensors").is_file():
            found.append((int(path.name.rsplit("-", 1)[1]), path))
    return sorted(found)[-1][1] if found else None


def task_key(row):
    return row["source"] if row.get("task") == "complete_short" else row.get("task")


def frozen_inputs():
    assert file_sha(PLAN) == PLAN_SHA, "exposure plan hash changed"
    assert file_sha(CONTROL) == schedule.CONTROL_SHA, "control execution file hash changed"
    control = read_jsonl(CONTROL)
    expected, steps = schedule.order_rows(control)
    rows = read_jsonl(R / "config/execution_dataset.jsonl")
    assert rows == expected, "reordered dataset is not the deterministic schedule"
    recorded = read_jsonl(R / "config/step_schedule.jsonl")
    assert recorded == steps, "saved step schedule does not match the builder"
    assert sum(row["supervised_tokens"] for row in rows[:4000]) == schedule.TOTAL_SUPERVISED
    assert sum(row["supervised_tokens"] for row in rows[:1280]) == schedule.STAGE1_TOKENS
    assert all(row["split"] == "validation" for row in rows[4000:])
    return rows[:4000], rows[4000:], steps


def main():
    report = {
        "status": "FAIL",
        "steps": [],
        "logs": [],
        "evaluations": [],
        "checkpoints": [],
        "batches": [],
        "denominators": [],
        "optimizer_steps": 0,
        "loss": "token_mean",
    }
    try:
        train(report)
    except BaseException as exc:
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
        report["status"] = "FAIL"
        raise
    finally:
        dump(R / "metrics/training.json", report)


def train(report):
    trainrows, valrows, steps = frozen_inputs()
    os.environ.update(json.loads((R / "config/environment.json").read_text(encoding="utf-8")))
    resume = latest_verified()
    if resume is not None:
        os.environ["RESUME_FROM_CHECKPOINT"] = str(resume)
        report["resume_from"] = str(resume)
    else:
        os.environ["RESUME_FROM_CHECKPOINT"] = ""
        report["resume_from"] = None
    host = resources()
    dump(R / "raw/worker_preflight.json", host)
    from host_finetune import finetune as ft
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from torch.utils.data import SequentialSampler
    from transformers import Trainer, TrainerCallback

    source = inspect.getsource(Trainer.training_step)
    assert "num_items_in_batch is None" in source, "training_step no longer gates the accumulation division"
    assert "loss *= self.args.gradient_accumulation_steps" not in source

    original_class = install_policy(ft)
    filter_original = ft._filter_sft_config_kwargs

    def configure(kwargs):
        out = filter_original(kwargs)
        out.update(logging_steps=1, max_steps=250, num_train_epochs=1, save_steps=25, eval_steps=50, save_total_limit=3)
        assert out["gradient_checkpointing"] and out["bf16"] and not out["fp16"]
        assert out["save_steps"] == 25 and out["eval_steps"] == 50 and out["max_steps"] == 250
        return out

    ft._filter_sft_config_kwargs = configure
    loader = ft.FastLanguageModel.from_pretrained

    def checked_loader(*args, **kwargs):
        quantization = kwargs.get("quantization_config")
        assert quantization is not None, "refuse quantization fallback"
        assert quantization.bnb_4bit_quant_type == "nf4" and quantization.bnb_4bit_use_double_quant
        assert quantization.bnb_4bit_compute_dtype == torch.bfloat16
        return loader(*args, **kwargs)

    ft.FastLanguageModel.from_pretrained = checked_loader

    class NoExtraBest(TrainerCallback):
        def __init__(self, *args, **kwargs):
            self.paths = {}
            self.best = {}

    ft.BestMetricCheckpointCallback = NoExtraBest
    captured = []

    class Metrics(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            captured[0].step_tokens = 0
            dump(R / "raw/progress_heartbeat.json", {"time": time.time(), "global_step": state.global_step, "pid": os.getpid()})

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            assert grads and all(torch.isfinite(g).all().item() for g in grads), "nonfinite gradients"
            assert any(g.abs().max().item() > 0 for g in grads), "zero gradients"
            report["last_gradient"] = {
                "step": state.global_step + 1,
                "finite": True,
                "post_clip_norm": math.sqrt(sum(float(g.float().pow(2).sum()) for g in grads)),
            }

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - self.start
            trainer = captured[0]
            report["optimizer_steps"] = state.global_step
            if state.global_step >= 250:
                control.should_training_stop = True
            latest = next((row for row in reversed(report["logs"]) if "loss" in row), {})
            learning_rate = latest.get("learning_rate")
            if learning_rate is None and getattr(trainer, "lr_scheduler", None) is not None:
                learning_rate = trainer.lr_scheduler.get_last_lr()[0]
            step_record = {
                "step": state.global_step,
                "seconds": elapsed,
                "supervised_tokens": trainer.step_tokens,
                "tokens_per_second": trainer.step_tokens / elapsed if elapsed else None,
                "loss": latest.get("loss"),
                "learning_rate": learning_rate,
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "peak_reserved": torch.cuda.max_memory_reserved(),
                "gpu_used_mib": resources().get("gpu_used_mib"),
                "formats": steps[state.global_step - 1]["formats"],
                **report.get("last_gradient", {}),
            }
            planned = steps[state.global_step - 1]
            assert trainer.step_tokens == planned["supervised_tokens"], "window token count left the schedule"
            assert trainer.lr_scheduler.last_epoch == state.global_step, "scheduler was reset"
            if state.global_step == 80:
                assert trainer.cursor == 1280, "stage 1 did not consume exactly 1,280 articles"
            report["steps"].append(step_record)
            dump(R / "metrics/progress.json", {
                "status": "RUNNING",
                "global_step": state.global_step,
                "target_global_step": 250,
                "cursor": trainer.cursor,
                "last": step_record,
                "evaluations": report["evaluations"],
                "checkpoints": [row["step"] for row in report["checkpoints"]],
                "worker": "alive",
            })
            dump(R / "raw/progress_heartbeat.json", {"time": time.time(), "global_step": state.global_step, "pid": os.getpid()})

        def on_log(self, args, state, control, logs=None, **kwargs):
            for key in ("loss", "grad_norm", "learning_rate"):
                if key in (logs or {}):
                    assert math.isfinite(logs[key]), ("nonfinite log", key)
            report["logs"].append({"step": state.global_step, **(logs or {})})

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            loss = metrics["eval_loss"]
            assert math.isfinite(loss)
            trainer = captured[0]
            if trainer.reload_check:
                return
            report["evaluations"].append({"step": state.global_step, "loss": loss, "reduction": "token_mean"})
            if state.global_step > 8 and trainer.postwarm_losses and loss > trainer.postwarm_losses[-1]:
                trainer.increases += 1
            elif state.global_step > 8:
                trainer.increases = 0
            if state.global_step > 8:
                trainer.postwarm_losses.append(loss)

    Original = ft.SFTTrainer

    class Capture(Original):
        def __init__(self, *args, **kwargs):
            self.expected_train = [canonical(kwargs["processing_class"], row) for row in trainrows]
            self.expected_val = {tuple(item["input_ids"]): item for item in [canonical(kwargs["processing_class"], row) for row in valrows]}
            for name in ("train_dataset", "eval_dataset"):
                kwargs[name] = tokenize_dataset(kwargs[name], kwargs["processing_class"], 16384)
            round_trip(kwargs["args"], R / "raw/training_args.bin", original_class)
            super().__init__(*args, **kwargs)
            restore_training(self.model)
            resumed = json.loads((resume / "trainer_state.json").read_text(encoding="utf-8"))["global_step"] if resume else 0
            self.cursor = resumed * 16
            self.in_training_step = False
            self.step_tokens = 0
            self.reload_check = False
            self.increases = 0
            self.postwarm_losses = []
            self.best_loss = math.inf
            self.events = {}
            self.window_tokens = None
            self.window_counts = None
            self.window_denominator = None
            self.window_index = 0
            self.reference_adapter_config = None
            self.dataset_sha = file_sha(R / "config/execution_dataset.jsonl")
            for name, module in self.model.named_modules():
                if name.endswith(".layers.0") or name.endswith(".layers.31"):
                    self.events[name] = []

                    def hook(module, args, key=name):
                        if self.in_training_step:
                            self.events[key].append(torch.is_grad_enabled())

                    module.register_forward_pre_hook(hook)
            assert len(self.events) == 2
            assert self.args.get_warmup_steps(250) == 8, "warmup is not 8 steps"
            assert self.args.lr_scheduler_type == "cosine" and self.args.max_steps == 250
            assert self.args.max_grad_norm == 0.3 and self.args.learning_rate == 1e-4 and self.args.seed == 42
            assert self.model_accepts_loss_kwargs, "model would make Trainer divide token-mean loss by 16"
            assert not accumulation_divisor_applied(num_items_in_batch_supplied=True, model_accepts_loss_kwargs=True)
            self.probe = next(p for n, p in self.model.named_parameters() if p.requires_grad and "lora_B" in n)
            self.before = self.probe.detach().cpu().clone()
            captured.append(self)
            self.add_callback(Metrics())

        def _get_train_sampler(self, *args, **kwargs):
            return SequentialSampler(self.train_dataset)

        def get_batch_samples(self, *args, **kwargs):
            batches, denominator = super().get_batch_samples(*args, **kwargs)
            if batches and not self.reload_check:
                counts = [int((batch["labels"][..., 1:] != -100).sum()) for batch in batches]
                assert denominator is not None and int(denominator) == sum(counts), ("accumulation denominator", denominator, counts)
                self.window_tokens = sum(counts)
                report["denominators"].append({
                    "cursor": self.cursor,
                    "microbatches": len(batches),
                    "supervised_tokens": self.window_tokens,
                    "actual": int(denominator),
                })
            return batches, denominator

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
            if self.in_training_step:
                assert num_items_in_batch is not None and int(num_items_in_batch) == self.window_tokens, "token-count item total changed"
                report["loss_contract"] = "token_mean"
            return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch, **kwargs)

        def _prepare_inputs(self, inputs):
            assert torch.backends.cuda.cudnn_sdp_enabled() and not any([
                torch.backends.cuda.math_sdp_enabled(),
                torch.backends.cuda.flash_sdp_enabled(),
                torch.backends.cuda.mem_efficient_sdp_enabled(),
            ])
            batch = super()._prepare_inputs(inputs)
            if "input_ids" in batch:
                if self.in_training_step:
                    expected = self.expected_train[self.cursor]
                else:
                    width = int(batch["attention_mask"][0].sum())
                    expected = self.expected_val[tuple(batch["input_ids"][0, :width].detach().cpu().tolist())]
                fingerprint = verify(batch, expected)
                if self.in_training_step:
                    row = trainrows[self.cursor]
                    fingerprint.update(task=row["task"], source=row["source"], group_id=row["group_id"], source_document_id=row["source_document_id"], visit=self.cursor)
                    self.cursor += 1
                    self.step_tokens += expected["supervised"]
                    report["batches"].append(fingerprint)
            return batch

        def training_step(self, *args, **kwargs):
            if (R / "raw/STOP").exists():
                report["stop_reason"] = "external_shutdown"
                raise SystemExit(0)
            assert flags(self.model) and all(flags(self.model).values())
            counts = {name: len(values) for name, values in self.events.items()}
            self.in_training_step = True
            try:
                loss = super().training_step(*args, **kwargs)
            except torch.cuda.OutOfMemoryError as exc:
                report["stop_reason"] = "cuda_oom"
                dump(R / "raw/allocation_failure.json", {"error": repr(exc)})
                raise
            finally:
                self.in_training_step = False
            assert torch.isfinite(loss).all().item(), "nonfinite loss"
            for name, values in self.events.items():
                assert values[counts[name]:] == [False, True], ("recomputation lost", name)
            return loss

        def _save_checkpoint(self, *args, **kwargs):
            rng_before = capture_rng()
            self.checkpoint_rng_before = rng_before
            try:
                return self._verified_save(*args, **kwargs)
            finally:
                restore_rng(rng_before)
                assert equal(rng_before, capture_rng())

        def _verified_save(self, *args, **kwargs):
            assert self.args.save_total_limit == 3
            assert resources()["disk_free_bytes"] >= checkpoint_reserve(1 << 20)

            def write():
                return super(Capture, self)._save_checkpoint(*args, **kwargs)

            save_without_mutating_args(self.args, write, persistent_limit=3)
            path = (R / "adapter" / f"checkpoint-{self.state.global_step}").resolve()
            try:
                entry = verify_checkpoint(self, path)
            except Exception as exc:
                quarantine_checkpoint(path, R, exc)
                raise
            retain_verified(R / "adapter", limit=3)
            report["checkpoints"].append(entry)

    def verify_checkpoint(trainer, path):
        required = ["adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin"]
        assert all((path / name).is_file() and (path / name).stat().st_size for name in required)
        verify_saved_args(trainer.args, path / "training_args.bin", original_class)
        saved_config = canonicalize_adapter_config(json.loads((path / "adapter_config.json").read_text(encoding="utf-8")))
        if trainer.reference_adapter_config is None:
            trainer.reference_adapter_config = saved_config
            dump(R / "raw/adapter_config_reference.json", saved_config)
        else:
            assert_adapter_configs_equivalent(trainer.reference_adapter_config, saved_config)
        reject_identity_change(
            {
                "learning_rate": 0.0001,
                "scheduler_horizon": 250,
                "sampler_cursor": trainer.cursor,
                "gradient_accumulation_steps": 16,
                "eval_steps": 50,
                "save_steps": 25,
                "bf16": True,
                "fp16": False,
                "loss_normalization": "token_mean",
                "dataset_sha256": trainer.dataset_sha,
            },
            {
                "learning_rate": trainer.args.learning_rate,
                "scheduler_horizon": trainer.args.max_steps,
                "sampler_cursor": trainer.cursor,
                "gradient_accumulation_steps": trainer.args.gradient_accumulation_steps,
                "eval_steps": trainer.args.eval_steps,
                "save_steps": trainer.args.save_steps,
                "bf16": bool(trainer.args.bf16),
                "fp16": bool(trainer.args.fp16),
                "loss_normalization": "token_mean",
                "dataset_sha256": trainer.dataset_sha,
            },
        )
        optimizer = torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
        assert optimizer["state"] and optimizer["param_groups"]
        del optimizer
        scheduler = torch.load(path / "scheduler.pt", map_location="cpu", weights_only=True)
        assert scheduler["last_epoch"] == trainer.state.global_step
        del scheduler
        saved = load_file(str(path / "adapter_model.safetensors"), device="cpu")
        live = get_peft_model_state_dict(trainer.model)
        assert len(saved) == 448 and set(saved) == set(live) and all(torch.equal(value, live[key].detach().cpu()) for key, value in saved.items())
        assert equal(normalize_rng(load_rng(path / "rng_state.pth")), trainer.checkpoint_rng_before)
        entry = {"step": trainer.state.global_step, "adapter_sha256": sha(path / "adapter_model.safetensors"), "path": str(path.relative_to(R)), "status": "PASS", "verified": True}
        current = next((row for row in reversed(report["evaluations"]) if row["step"] == trainer.state.global_step), None)
        if current is not None:
            trainer.reload_check = True
            try:
                reloaded = trainer.evaluate()["eval_loss"]
            finally:
                trainer.reload_check = False
                restore_training(trainer.model)
            assert abs(reloaded - current["loss"]) < 1e-4, ("reload loss mismatch", current["loss"], reloaded)
            entry.update(loss=current["loss"], reloaded_loss=reloaded)
            if current["loss"] < trainer.best_loss:
                temporary = R / "best_pending"
                best = R / "best_checkpoint"
                if temporary.exists():
                    shutil.rmtree(temporary)
                shutil.copytree(path, temporary)
                assert sha(temporary / "adapter_model.safetensors") == entry["adapter_sha256"]
                if best.exists():
                    shutil.rmtree(best)
                temporary.rename(best)
                trainer.best_loss = current["loss"]
                report["best_checkpoint"] = entry | {"path": "best_checkpoint"}
        state = {
            "global_step": trainer.state.global_step,
            "cursor": trainer.cursor,
            "best_loss": trainer.best_loss,
            "loss": "token_mean",
            "plan_sha256": PLAN_SHA,
            "dataset_sha256": trainer.dataset_sha,
            "recoverable_optimizer_boundary": True,
        }
        dump(path / "continuation_state.json", state)
        del saved, live
        return entry

    ft.SFTTrainer = Capture
    original_train = Capture.train

    def checked_train(self, *args, **kwargs):
        restore_training(self.model)
        import transformers.modeling_utils as modeling
        from unsloth_zoo.gradient_checkpointing import unsloth_checkpoint
        assert modeling.checkpoint is unsloth_checkpoint
        for dataset, expected in ((self.train_dataset, self.expected_train), (self.eval_dataset, list(self.expected_val.values()))):
            for index, row in enumerate(dataset):
                verify(self.data_collator([row]), expected[index])
        self.reference_adapter_config = None
        report["initial_validation"] = self.evaluate()["eval_loss"]
        restore_training(self.model)
        if resume is not None:
            kwargs["resume_from_checkpoint"] = str(resume)
        return original_train(self, *args, **kwargs)

    Capture.train = checked_train
    candidate = REPO / "experiments/EXP-20261110-005-blackwell-attention/config/candidate.py"
    spec = importlib.util.spec_from_file_location("cudnn_candidate", candidate)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    started = time.time()
    with module.native_cudnn_attention():
        ft.main()
        trainer = captured[0]
        if not report.get("stop_reason"):
            assert trainer.state.global_step == 250 and trainer.cursor == 4000
        final = R / "adapter" / f"checkpoint-{trainer.state.global_step}" / "adapter_model.safetensors"
        tokens = sum(row["supervised_tokens"] for row in report["steps"])
        seconds = sum(row["seconds"] for row in report["steps"])
        outcome = "PASS" if trainer.state.global_step == 250 and not report.get("stop_reason") else "STOPPED"
        report.update(
            status=outcome,
            optimizer_steps=trainer.state.global_step,
            actual_examples=trainer.cursor,
            supervised_tokens=tokens,
            tokens_per_second=(tokens / seconds if seconds else None),
            duration_seconds=time.time() - started,
            train_seconds=seconds,
            final_adapter_sha256=sha(final) if final.is_file() else None,
            final_checkpoint=str(final.parent.relative_to(R)) if final.is_file() else None,
            plan_sha256=PLAN_SHA,
            loss_contract=report.get("loss_contract"),
        )


if __name__ == "__main__":
    main()
