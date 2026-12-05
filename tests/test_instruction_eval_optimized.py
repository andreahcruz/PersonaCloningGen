import json
from types import SimpleNamespace

import pytest

from host_finetune import instruction_eval_optimized as opt


def prompts():
    return [{"id": f"{task}-{i}", "task": task, "group_id": f"g-{i}",
             "prompt": "Write about independent founders and control.",
             "prompt_tokens": i + 10, "max_new_tokens": 768 if task == "complete_blog" else 384}
            for task in opt.TASKS for i in range(8)]


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": True}
        return messages[0]["content"]

    def __call__(self, text):
        return {"input_ids": [1, 2, 3]}


def test_guard_preserves_normal_words_and_frozen_request():
    task = "Write about independent founders maintaining control."
    text = "Independent founders keep control of the hiring process."
    actual = opt.judge_request(task, text)
    messages, _, limits = opt.build_messages(task, text)
    assert actual == {"body": opt.request_body(messages), "limits": limits}
    payload = json.loads(actual["body"]["messages"][1]["content"])
    assert payload["candidate_text"] == text
    assert set(payload) == {"task", "candidate_text"}


def test_padding_masks_and_equal_budget_batches():
    jobs = [{"input_ids": [4, 5]}, {"input_ids": [6]}]
    assert opt.left_pad(jobs, 99) == {"input_ids": [[4, 5], [99, 6]], "attention_mask": [[1, 1], [0, 1]]}
    ps = prompts()
    cached = opt.tokenize_prompts(ps, Tokenizer())
    b1 = opt.schedule(ps, cached, "control", 1)
    b2 = opt.schedule(ps, cached, "control", 2)
    assert [opt.key(b["jobs"][0]) for b in b1] == [("control", p["id"], s) for p in ps for s in (42, 43, 44)]
    assert {opt.key(j) for b in b2 for j in b["jobs"]} == {opt.key(b["jobs"][0]) for b in b1}
    assert b2 == opt.schedule(ps, cached, "control", 2)
    for b in b2:
        assert len({j["seed"] for j in b["jobs"]}) == 1
        assert len({j["budget"] for j in b["jobs"]}) == 1
        assert len({j["task"] for j in b["jobs"]}) == 1


def test_benchmark_is_balanced_and_metadata_only():
    ps = prompts()
    selected = opt.select_prompts(ps, True)
    assert len(selected) == 18
    assert all(sum(p["task"] == task for p in selected) == 6 for task in opt.TASKS)
    assert opt.select_prompts(list(reversed(ps)), True) == selected
    with pytest.raises(ValueError, match="duplicate"):
        opt.select_prompts(ps + [ps[0]], False)


def test_no_silent_truncation():
    class TooLong(Tokenizer):
        def __call__(self, text):
            return {"input_ids": list(range(2040))}
    with pytest.raises(ValueError, match="budget"):
        opt.tokenize_prompts(prompts(), TooLong())


def test_eos_trimming_includes_eos_but_not_batch_padding():
    assert opt.trim_output([7, 9, 9, 9], {9}, 4) == ([7, 9], "eos")
    assert opt.trim_output([7, 8], {9}, 2) == ([7, 8], "length")
    assert opt.trim_output([7], {9}, 2) == ([7], "unexpected_short_output")


def saved_fixture(tmp_path):
    ps = prompts()[:2]
    batch = opt.schedule(ps, opt.tokenize_prompts(ps, Tokenizer()), "control", 2)[0]
    rows = [{k: j[k] for k in ("arm", "id", "seed")} for j in batch["jobs"]]
    path = tmp_path / "raw/batches" / (batch["batch_id"] + ".json")
    value = {"identity": "test", "batch_id": batch["batch_id"], "rows": rows}
    return batch, path, value


def test_atomic_batch_resume_and_export(tmp_path):
    batch, path, value = saved_fixture(tmp_path)
    path.parent.mkdir(parents=True)
    path.with_suffix(".json.tmp").write_text('{"partial":')
    assert opt.load_batch(path, "test", batch) is None
    opt.save_batch(path, value)
    assert opt.load_batch(path, "test", batch) == value
    assert opt.export_jsonl(tmp_path, [batch], "test") == value["rows"]
    with pytest.raises(FileExistsError):
        opt.save_batch(path, value)
    with pytest.raises(ValueError, match="incompatible"):
        opt.load_batch(path, "wrong", batch)


def test_reject_corruption_and_membership_change(tmp_path):
    batch, path, value = saved_fixture(tmp_path)
    opt.save_batch(path, value)
    content = json.loads(path.read_text())
    content["payload"]["rows"][0]["seed"] = 99
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="corrupt"):
        opt.load_batch(path, "test", batch)
    content["sha256"] = opt.digest(content["payload"])
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="membership"):
        opt.load_batch(path, "test", batch)


def test_single_writer_lock(tmp_path):
    with opt.exclusive_run(tmp_path):
        with pytest.raises(FileExistsError):
            with opt.exclusive_run(tmp_path):
                pass
        assert (tmp_path / "writer.lock").exists()
    assert not (tmp_path / "writer.lock").exists()


def test_inference_gate_precedes_gpu_imports():
    with pytest.raises(ValueError, match="requires"):
        opt.run_generation(SimpleNamespace(execute=False, gpu_idle_confirmed=False), [])


def test_plan_has_no_inference(monkeypatch, capsys):
    monkeypatch.setattr(opt.reference, "sha256_file", lambda _: opt.reference.PROMPT_SHA256)
    monkeypatch.setattr(opt.reference, "load_jsonl", lambda _: prompts())
    monkeypatch.setattr(opt, "cpu_plan", lambda ps: opt.select_prompts(ps, True))
    monkeypatch.setattr(opt, "run_generation", lambda *a: pytest.fail("inference called"))
    opt.main(["plan"])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "CPU_PLAN_NO_INFERENCE"
    assert result["outputs_per_arm_per_mode"] == 54


def test_judge_scorer_uses_fixed_guard_and_retains_response_timing(monkeypatch):
    monkeypatch.setattr(opt.reference, "judge_identity", lambda: None)
    bodies = []
    def call(path, body):
        bodies.append(body)
        return {"message": {"content": '{"coherence":3,"clarity":3,"structure":3,"usefulness":3}'}, "total_duration": 12}
    monkeypatch.setattr(opt.reference, "_ollama", call)
    result = opt.score_candidate("Write about independent founders.", "Independent founders control hiring.")
    assert result["valid"]
    assert result["attempts"][0]["total_duration"] == 12
    assert "Independent founders control hiring." in bodies[0]["messages"][1]["content"]


def test_judge_rejects_partial_or_duplicate_population():
    ps = prompts()
    rows = [{**p, "arm": arm, "seed": seed, "text": "Text"}
            for arm in ("control", "independent") for p in ps for seed in (42, 43, 44)]
    opt.validate_generation_rows(rows, ps)
    with pytest.raises(ValueError, match="all unique"):
        opt.validate_generation_rows(rows[:-1], ps)
    with pytest.raises(ValueError, match="all unique"):
        opt.validate_generation_rows(rows[:-1] + [rows[0]], ps)
    rows[0]["prompt"] = "changed"
    with pytest.raises(ValueError, match="metadata"):
        opt.validate_generation_rows(rows, ps)


def test_registered_manifest_and_completion_recovery(tmp_path, monkeypatch):
    from pathlib import Path
    source_text = (opt.REPO / opt.reference.ROOT / "manifest.yaml").read_text(encoding="utf-8")
    source = tmp_path / "experiments/source/manifest.yaml"
    source.parent.mkdir(parents=True)
    source.write_text(source_text, encoding="utf-8")
    monkeypatch.setattr(opt, "REPO", tmp_path)
    monkeypatch.setattr(opt.reference, "ROOT", Path("experiments/source"))
    monkeypatch.setattr(opt, "gpu_snapshot", lambda: "not queried in CPU test")
    def checked_output(command, **kwargs):
        if command[:2] == ["git", "status"]:
            return " M test"
        if command[:2] == ["git", "rev-parse"]:
            return "test-commit"
        return "test-package==1\n"
    monkeypatch.setattr(opt.subprocess, "check_output", checked_output)
    root = tmp_path / "experiments/EXP-20261108-999-synthetic"
    spec = {"adapter_files": {"adapter": "hash"}, "base_sha256": "base"}
    with opt.exclusive_run(root):
        opt.prepare_manifest(root, spec)
        opt.prepare_manifest(root, spec)
        with pytest.raises(ValueError, match="changed"):
            opt.prepare_manifest(root, {**spec, "changed": True})
        batch, path, payload = saved_fixture(root)
        for r in payload["rows"]:
            r.update(task="complete_blog", output_tokens=10)
        payload.update(generation_seconds=2, wall_seconds=3, peak_allocated_bytes=100,
                       peak_reserved_bytes=200, cold_first_batch_in_process=False)
        opt.save_batch(path, payload)
        opt.finalize_generation(root, [batch], "test", "benchmark", 0)
        summary = json.loads((root / "metrics/summary.json").read_text())
        assert summary["outputs"] == 2
        assert summary["by_task"]["complete_blog"]["tokens_per_second"] == 10
        assert json.loads((root / "manifest.yaml").read_text())["status"] == "benchmark_complete"
