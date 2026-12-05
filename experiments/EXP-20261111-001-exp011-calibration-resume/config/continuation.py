import sys
from pathlib import Path
V=Path(__file__).resolve().parents[1]
PARENT=V.parent/'EXP-20261110-011-calibrated-pilot-evaluation'
sys.path.insert(0,str(PARENT/'config'))
from common import obj,read,dump,sha,atomic,frozen

def cell_path(mode,arm,case):
    old=PARENT/'raw/generations'/mode/arm/(case+'.json')
    new=V/'raw/generations'/mode/arm/(case+'.json')
    assert not (old.exists() and new.exists()),'duplicate cross-run cell'
    return old if old.exists() else new

def verify():
    frozen()
    for p in (PARENT/'raw/generations/fixed/M1').glob('*.json'):
        assert sha(p)==obj(V/'raw/protected_inputs.json')[str(p.relative_to(V.parents[1]))],'completed base changed'
    if (V/'config/frozen_v2.json').exists():
        for name,h in obj(V/'config/frozen_v2.json').items():assert sha(V/'config'/name)==h,name
