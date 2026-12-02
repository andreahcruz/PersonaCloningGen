"""Pack what notebook 08 needs into one zip: evaluator code, the portable classifier, the copy index, the evaluation
prompts and the private references. A manifest inside lists every file's SHA-256; the notebook checks them.

    python -X utf8 make_eval_bundle.py          ->  ../upload/musk_eval_bundle.zip
"""
import hashlib
import json
import pathlib
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CODE = ["musk_eval.py", "portable_classifier.py", "textclean.py", "textprep.py", "stats.py", "eval_charts.py",
        "generate_eval_outputs.py", "plot_eval.py"]
MODEL = ["portable_style.npz", "portable_all.npz", "train_copy_index.npz", "model_card.json"]
EVAL = ["eval_prompts_val.jsonl", "eval_prompts_test.jsonl", "eval_prompts_chrono_test.jsonl", "eval_refs.jsonl",
        "eval_prompts_report.json"]


def main():
    files = [(HERE / f, f"evaluator/{f}") for f in CODE] + [(HERE / "model" / f, f"evaluator/model/{f}") for f in MODEL] \
        + [(ROOT / "eval" / f, f"eval/{f}") for f in EVAL]
    out = ROOT / "upload" / "musk_eval_bundle.zip"
    out.parent.mkdir(exist_ok=True)
    manifest = {arc: hashlib.sha256(src.read_bytes()).hexdigest() for src, arc in files}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in files:
            z.write(src, arc)
        z.writestr("bundle_manifest.json", json.dumps(manifest, indent=2) + "\n")
    print("wrote", out, f"({out.stat().st_size / 1e6:.1f} MB, {len(files)} files)")
    print("sha256", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
