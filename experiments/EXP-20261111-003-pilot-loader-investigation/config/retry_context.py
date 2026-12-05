import sys,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1]
Q=R.parent/'EXP-20261111-002-generation-ram-qualification'
sys.path.insert(0,str(Q/'config'))
from qualification import PARENT,obj,read,dump,sha,atomic,verify as prior_verify

def verify():
    prior_verify()
    for name,h in obj(Q/'raw/pilot_code_identity.json').items():assert sha(Q/'config'/name)==h,name
    if (R/'config/retry_frozen.json').exists():
        for name,h in obj(R/'config/retry_frozen.json').items():assert sha(R/'config'/name)==h,name
