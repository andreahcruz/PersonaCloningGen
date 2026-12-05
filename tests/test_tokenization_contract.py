import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from host_finetune import tokenization_contract as c


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(c.ROOT / "host_finetune/output/lemkin_lora_relabel", local_files_only=True)


@pytest.fixture(scope="module")
def short(tokenizer):
    row = {"instruction": "Write a complete blog post.", "input": "",
           "output": "First hire for a repeatable sales motion. Keep the founder involved until the playbook works."}
    return c.prepare_fixture(tokenizer, row, 512, "canonical-chat.v1")


def test_same_installed_path_reproduces_duplicate_bos(tokenizer):
    row = json.loads((c.ROOT / "experiments/EXP-20261110-002-long-context-feasibility/config/512/dataset.jsonl").read_text(encoding="utf-8").splitlines()[0])
    r = c.prepare_fixture(tokenizer, row, 512)
    assert r["prepared_ids"] == [tokenizer.bos_token_id] + r["reference_ids"]
    assert (r["reference_length"], r["prepared_length"]) == (508, 509)
    with pytest.raises(ValueError, match="differs"):
        c.validate(r, tokenizer)


def test_proposed_pretokenized_path_and_actual_collator(short, tokenizer):
    assert c.validate(short, tokenizer)
    assert short["final_collator"] == "DataCollatorForSeq2Seq"
    assert short["padding_free_arg"] and not short["final_padding_free"]
    assert "attention_mask" in short["batch"] and "position_ids" not in short["batch"]


@pytest.mark.parametrize("limit", [512, 2048, 4096, 8192, 16384])
def test_real_full_documents_and_no_truncation(limit, tokenizer):
    path = c.ROOT / f"experiments/EXP-20261110-002-long-context-feasibility/config/{limit}/dataset.jsonl"
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    source = (c.ROOT / "data/cleaned" / row["source_file"]).read_text(encoding="utf-8").splitlines()
    assert json.loads(source[row["source_line"]-1])["content"].strip() == row["output"]
    r = c.prepare_fixture(tokenizer, row, limit, "canonical-chat.v1")
    assert c.validate(r, tokenizer)
    with pytest.raises(ValueError, match="refusing truncation"):
        c.prepare_fixture(tokenizer, row, r["reference_length"] - 1, "canonical-chat.v1")


@pytest.mark.parametrize("defect", ["duplicate_bos", "missing_first_target", "missing_eot", "reorder", "prompt_unmasked", "bad_positions", "capacity"])
def test_reject_defects(short, tokenizer, defect):
    r = copy.deepcopy(short)
    if defect == "duplicate_bos": r["prepared_ids"].insert(0, tokenizer.bos_token_id)
    elif defect == "missing_first_target": r["prepared_labels"][r["assistant_start"]] = -100
    elif defect == "missing_eot": r["prepared_labels"][-1] = -100
    elif defect == "reorder": r["prepared_ids"][5:7] = list(reversed(r["prepared_ids"][5:7]))
    elif defect == "prompt_unmasked": r["prepared_labels"][1] = r["prepared_ids"][1]
    elif defect == "bad_positions": r["batch"]["position_ids"] = [[0] * len(r["prepared_ids"])]
    elif defect == "capacity": r["capacity"] = 1
    with pytest.raises(ValueError): c.validate(r, tokenizer)


def test_padding_free_boundaries_and_repeated_context_masking(tokenizer):
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    row = {"instruction": "Continue this article.", "input": "Earlier context must remain masked.", "output": "The next step is to hire carefully."}
    r = c.prepare_fixture(tokenizer, row, 512, "canonical-chat.v1")
    assert c.validate(r, tokenizer)
    collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id, padding_free=True)
    example = {"input_ids": r["prepared_ids"], "labels": r["prepared_labels"]}
    b = collator([example, example])
    n = len(r["prepared_ids"])
    assert b["position_ids"].tolist() == [list(range(n)) * 2]
    assert b["labels"][0, n].item() == -100
    assert (b["labels"] != -100).sum().item() == 2 * r["prepared_supervised"]


def test_resource_monitor_boundaries_and_timeout_source():
    path = c.ROOT / "experiments/EXP-20261110-002-long-context-feasibility/config/run.py"
    safe = c.extract(path, "safe", {})
    r = {"ram_available_bytes": 4*1024**3, "gpu_total_mib": 16303, "gpu_used_mib": 14767,
         "disk_free_bytes": 4*1024**3, "commit_used_bytes": 90, "commit_limit_bytes": 100}
    assert safe(r)
    for field, bad in [("ram_available_bytes", 1), ("gpu_used_mib", 14768), ("disk_free_bytes", 0), ("commit_used_bytes", 91)]:
        assert not safe({**r, field: bad})
    # Parsing/monitor failures must surface, not silently become safe.
    with pytest.raises(KeyError): safe({})


def test_utf8_redirected_nested_process(tmp_path):
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": "-1"}
    child = "import sys; print(chr(0x1f9a5)+' child');assert sys.stdout.encoding=='utf-8'"
    parent = "import sys,subprocess,os;print(chr(0x1f9a5)+' parent',flush=True);subprocess.run([sys.executable,'-c',"+repr(child)+"],env=os.environ.copy(),check=True)"
    p = subprocess.run([sys.executable, "-c", parent], env=env, capture_output=True)
    assert p.returncode == 0 and p.stdout.decode("utf-8").count(chr(0x1f9a5)) == 2


def test_no_unintended_gpu_or_unsloth_import():
    assert not torch.cuda.is_initialized()
    assert "unsloth" not in sys.modules


def test_capture_precedes_failure(short, tokenizer, tmp_path):
    broken = copy.deepcopy(short)
    broken["prepared_ids"].insert(0, tokenizer.bos_token_id)
    p = tmp_path / "failed.json"
    with pytest.raises(ValueError): c.capture_and_validate(broken, tokenizer, p)
    assert json.loads(p.read_text())["prepared_ids"] == broken["prepared_ids"]


def test_actual_resource_parser_and_malformed_input(monkeypatch, tmp_path):
    import ctypes
    import psutil
    monkeypatch.setattr(psutil, "swap_memory", lambda: SimpleNamespace(used=0, sin=0, sout=0))
    response = ["1000, 16303, 5"]
    ns = {"ctypes": ctypes, "subprocess": SimpleNamespace(check_output=lambda *a,**k: response[0]),
          "time": SimpleNamespace(time=lambda: 0), "shutil": SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=10*1024**3)),
          "REPO": tmp_path, "paging_sample": lambda: 0}
    resource = c.extract(c.ROOT / "experiments/EXP-20261110-002-long-context-feasibility/config/run.py", "resources", ns)
    record = resource()
    assert record["gpu_used_mib"] == 1000 and record["gpu_total_mib"] == 16303
    response[0] = "unavailable, invalid"
    with pytest.raises(ValueError): resource()


@pytest.mark.parametrize("failure", ["resource", "timeout", "worker", "paging"])
def test_actual_supervisor_failure_paths(tmp_path, failure):
    from types import SimpleNamespace
    path = c.ROOT / "experiments/EXP-20261110-002-long-context-feasibility/config/run.py"
    (tmp_path / "raw").mkdir()
    (tmp_path / "metrics").mkdir()
    (tmp_path / "raw/protected.json").write_text("{}")
    safe_record = {"ram_available_bytes": 20*1024**3, "gpu_total_mib": 16303, "gpu_used_mib": 1000,
                   "disk_free_bytes": 10*1024**3, "commit_used_bytes": 20, "commit_limit_bytes": 100,
                   "gpu_util_pct": 10, "pagefile_used_bytes": 0, "pages_input_per_sec": 0}
    calls = []
    def resource():
        calls.append(1)
        if len(calls) > 1 and failure == "paging":
            return {**safe_record, "pages_input_per_sec": 2000, "gpu_util_pct": 0}
        return {**safe_record, "ram_available_bytes": 1} if len(calls) > 1 and failure == "resource" else safe_record
    class Process:
        returncode = 1 if failure == "worker" else None
        def poll(self): return self.returncode
        def terminate(self): self.returncode = 1
        def wait(self): return self.returncode
    if failure == "worker":
        (tmp_path / "metrics/512.json").write_text('{"status":"FAIL","error":"synthetic correctness failure"}')
    ticks = iter([0, 1, 40, 161, 162, 163, 164] if failure == "paging" else [0, 2000, 2100, 2200, 2300])
    def dump(p, value):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))
    ns = {"ROOT": tmp_path, "LIMITS": [512,2048], "resources": resource,
          "safe": c.extract(path, "safe", {}), "dump": dump, "json": json, "sha": lambda _: "",
          "sys": SimpleNamespace(executable="not-launched"), "os": os, "__file__": str(path),
          "time": SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None),
          "subprocess": SimpleNamespace(Popen=lambda *a,**k: Process(), STDOUT=-2)}
    c.extract(path, "run", ns)()
    summary = json.loads((tmp_path / "metrics/summary.json").read_text())
    assert summary["512"]["status"] == ("INCONCLUSIVE" if failure == "timeout" else "FAIL")
    assert summary["2048"]["status"] == "INCONCLUSIVE"
