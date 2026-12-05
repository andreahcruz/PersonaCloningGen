"""References only: frozen execution rows are never rebuilt or sliced."""
import json
from pathlib import Path
R=Path(__file__).resolve().parents[1];BASE=R.parents[1];REPO=BASE.parents[1]
DATA=REPO/'experiments/EXP-20261111-007-multitask-preparation-repair'
def read(p):
    with Path(p).open(encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]
