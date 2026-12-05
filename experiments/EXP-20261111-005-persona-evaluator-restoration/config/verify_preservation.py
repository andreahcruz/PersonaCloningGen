"""Read-only SHA verification; writes evidence only in this new experiment."""
from pathlib import Path
import hashlib
import json

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


before = json.loads((E / 'raw/protected_before.json').read_text(encoding='utf-8'))
changed = [p for p, digest in before.items() if not (ROOT / p).is_file() or sha(ROOT / p) != digest]
result = {'status': 'PASS' if not changed else 'FAIL', 'protected_files': len(before),
          'changed_or_missing': changed,
          'scope': 'Every pre-existing EXP file (excluding Python caches), existing host_finetune Python sources and root adapter files enumerated before editing. No historical file is rewritten.'}
(E / 'metrics/preservation.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, indent=2))
raise SystemExit(bool(changed))
