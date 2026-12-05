import sys
from pathlib import Path
E=Path(__file__).resolve().parents[1]
L=E.parent/'EXP-20261111-003-pilot-loader-investigation'
sys.path.insert(0,str(L/'config'))
from retry_context import Q,PARENT,obj,read,dump,sha,atomic,verify as prior_verify
from continuation import V,cell_path

def verify():
    prior_verify()
    if (E/'config/frozen.json').exists():
        for name,h in obj(E/'config/frozen.json').items():assert sha(E/'config'/name)==h,name
