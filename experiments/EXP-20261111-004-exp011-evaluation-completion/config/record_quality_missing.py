"""CPU-only ledger for a calibration-failed channel, including unvisited pairs."""
import random
from execution import V,PARENT,obj,read,atomic

def main():
    assert not obj(V/'metrics/calibration_gate_v2.json')['components']['quality']['pass']
    written=0
    for case in read(PARENT/'config/suite.jsonl'):
        for mode in ['fixed','completion']:
            if case[mode+'_budget'] is None:continue
            path=V/'raw/scores'/mode/case['id']/'quality.json'
            if path.exists():continue
            order=['M0','M1'];random.Random(case['seed']+int(mode=='completion')).shuffle(order)
            atomic(path,{'case_id':case['id'],'family_id':case['group_id'],'mode':mode,'anonymous_key':dict(zip('AB',order)),'component':'quality','status':'not_scored_calibration_failed','result':None,'attempts':[]})
            written+=1
    print({'quality_missingness_records_added_without_judge_calls':written})

if __name__=='__main__':main()
