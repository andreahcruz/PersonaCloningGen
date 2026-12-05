import sys
from pathlib import Path
Q=Path(__file__).resolve().parents[1]
CONT=Q.parent/'EXP-20261111-001-exp011-calibration-resume'
sys.path.insert(0,str(CONT/'config'))
from continuation import PARENT,obj,read,dump,sha,atomic,verify as parent_verify

def verify():
    parent_verify()
    if (Q/'config/frozen.json').exists():
        for name,h in obj(Q/'config/frozen.json').items():assert sha(Q/'config'/name)==h,name
