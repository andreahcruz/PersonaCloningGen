"""Validate expected keys and judge-to-generation joins, not line counts."""
import hashlib,json,random,collections
from execution import E,V,PARENT,obj,read,dump,sha,cell_path,verify
from generation import validate_cell
from judge_contract_v2 import SYSTEMS,validate

def main():
    verify();cases=read(PARENT/'config/suite.jsonl');expected={};present={};missing=[];errors=[];score_status=collections.Counter();judge_calls=0;retry_calls=0;bad_attempts=0
    for case in cases:
        for mode in ['fixed','completion']:
            if case[mode+'_budget'] is None:continue
            for arm in ['M0','M1']:
                key=(arm,case['id'],case['seed'],mode);expected[key]=case;path=cell_path(mode,arm,case['id'])
                if not path.exists():missing.append(key);continue
                c=obj(path);validate_cell(c);present[key]=str(path)
            for component in ['style','quality','facts']:
                path=V/'raw/scores'/mode/case['id']/f'{component}.json'
                if not path.exists():score_status[component+':missing']+=1;continue
                record=obj(path);score_status[component+':'+record['status']]+=1
                if record['status']=='not_scored_calibration_failed':
                    assert not obj(V/'metrics/calibration_gate_v2.json')['components'][component]['pass'];assert record['result'] is None and not record['attempts'];continue
                attempts=record['attempts'];assert len(attempts)<=2;judge_calls+=len(attempts);retry_calls+=max(0,len(attempts)-1);bad_attempts+=sum(not x.get('valid',False) for x in attempts)
                if record['status']!='valid':continue
                assert obj(V/'metrics/calibration_gate_v2.json')['components'][component]['pass']
                validate(component,record['result'],record['request'])
                if attempts:
                    assert record['judge_digest']==obj(PARENT/'config/protocol.json')['judge']['digest']
                    assert record['revision_sha256']==sha(V/'config/revision.json')
                    assert record['parent_protocol_sha256']==sha(PARENT/'config/protocol.json')
                    assert record['system_sha256']==hashlib.sha256(SYSTEMS[component].encode()).hexdigest()
                    assert json.loads(attempts[-1]['response']['message']['content'])==record['result']
                order=['M0','M1'];random.Random(case['seed']+int(mode=='completion')).shuffle(order);keymap=dict(zip('AB',order))
                cells={side:obj(cell_path(mode,arm,case['id'])) for side,arm in keymap.items()}
                if component=='style':assert all(record['request'][side]==cells[side]['text'] for side in 'AB')
                if component=='quality':assert all(record['request']['candidates'][side]['text']==cells[side]['text'] for side in 'AB')
                if component=='facts':
                    for claim in record['request']['claims']:assert claim['text'] in cells[claim['id'][0]]['text']
                    assert record['request']['evidence'][0]['id']=='SOURCE' and record['request']['evidence'][0]['text']==case['reference_text']
    physical=[]
    for directory in [PARENT/'raw/generations',V/'raw/generations']:
        for p in directory.rglob('*.json'):
            c=obj(p);key=(c['blind_id'],c['case_id'],c['seed'],c['mode']);assert key in expected;physical.append(key)
    assert len(physical)==len(set(physical)),'duplicate generation keys across namespaces'
    counts=collections.Counter(k[0]+'/'+k[3] for k in present)
    dump(E/'metrics/integrity.json',{'status':'PASS' if not missing else 'PARTIAL','expected_generation_cells':len(expected),'actual_unique_cells':len(present),'missing_keys':missing,'counts':dict(counts),'families':len({c['group_id'] for c in cases}),'unique_expected_prompt_ids':len({c['id'] for c in cases}),'score_status':dict(score_status),'full_suite_judge_calls':judge_calls,'retry_calls':retry_calls,'invalid_attempts':bad_attempts,'weighting':'One final score per family/mode/component; retries never add observations. Modes analyzed separately.','orphan_tmp_files':[str(p) for p in (V/'raw').rglob('*.tmp')],'errors':errors})
    print({'generations':len(present),'missing':len(missing),'scores':dict(score_status),'judge_calls':judge_calls})

if __name__=='__main__':main()
