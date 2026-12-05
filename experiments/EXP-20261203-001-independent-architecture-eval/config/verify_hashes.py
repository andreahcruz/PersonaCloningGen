import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
expected = {
    ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter":
        "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a",
    ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735":
        "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43",
}
for path, target in expected.items():
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    print(path.name, digest.hexdigest() == target)
