"""CPU-only missingness ledger for frozen calibration-failed channels."""
import random
from common import R,obj,read,atomic

def main():
    gate=obj(R/'metrics/calibration_gate.json')
    for case in read(R/'config/suite.jsonl'):
        for mode in ['fixed','completion']:
            if mode=='completion' and case['completion_budget'] is None:continue
            order=['M0','M1'];random.Random(case['seed']+int(mode=='completion')).shuffle(order)
            for component,c in gate['components'].items():
                if c['pass']:continue
                path=R/'raw/scores'/mode/case['id']/f'{component}.json'
                if path.exists():continue
                atomic(path,{'case_id':case['id'],'family_id':case['group_id'],'mode':mode,'anonymous_key':dict(zip('AB',order)),'component':component,'status':'not_scored_calibration_failed','result':None,'attempts':[],'scope':'expected comparison slot; does not imply generation completion'})

if __name__=='__main__':main()
