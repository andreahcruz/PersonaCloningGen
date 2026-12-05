import hashlib,json,random,sys
from continuation import V,PARENT,obj,read,dump,atomic,sha,cell_path,verify
from judge import api,identity
from judge_contract_v2 import SYSTEMS,schema,validate,claims
from telemetry_v3 import phase

def call(component,payload,path):
    if path.exists():
        old=obj(path);assert old['revision_sha256']==sha(V/'config/revision.json');return old
    p=obj(PARENT/'config/protocol.json')['judge'];attempts=[];value=None
    s=schema(component,payload);messages=[{'role':'system','content':SYSTEMS[component]+'\nJSON schema: '+json.dumps(s)},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}]
    for i in range(p['attempts']):
        identity();response=None
        try:
            response=api('/api/chat',{'model':p['model'],'stream':False,'format':s,'keep_alive':300,'options':{'seed':298,'temperature':0,'num_ctx':16384,'num_predict':1536 if component=='facts' else 512},'messages':messages})
            value=json.loads(response['message']['content']);validate(component,value,payload)
        except (OSError,KeyError,TypeError,ValueError,AssertionError) as exc:
            attempts.append({'attempt':i+1,'error':repr(exc),'response':response});value=None
        else:attempts.append({'attempt':i+1,'response':response,'valid':True});break
    record={'component':component,'status':'valid' if value is not None else 'invalid','result':value,'attempts':attempts,'request':payload,'format_schema':s,'system_sha256':hashlib.sha256(SYSTEMS[component].encode()).hexdigest(),'revision_sha256':sha(V/'config/revision.json'),'parent_protocol_sha256':sha(PARENT/'config/protocol.json'),'judge_digest':p['digest']}
    atomic(path,record);return record

def calibration():
    for f in obj(V/'config/calibration_v2.json'):
        call(f['component'],f['payload'],V/'raw/calibration'/f"{f['id']}.json")

def suite(category):
    gate=obj(V/'metrics/calibration_gate_v2.json');anchors=obj(PARENT/'config/style_anchors.json');bio=obj(PARENT/'config/bio_evidence.json')
    for case in read(PARENT/'config/suite.jsonl'):
        if case['category']!=category:continue
        for mode in ['fixed','completion']:
            if mode=='completion' and case['completion_budget'] is None:continue
            paths={b:cell_path(mode,b,case['id']) for b in ['M0','M1']}
            order=['M0','M1'];random.Random(case['seed']+int(mode=='completion')).shuffle(order);key=dict(zip('AB',order));meta={'case_id':case['id'],'family_id':case['group_id'],'mode':mode,'anonymous_key':key}
            for component in ['style','quality','facts']:
                path=V/'raw/scores'/mode/case['id']/f'{component}.json'
                if path.exists():continue
                if not gate['components'][component]['pass'] or not all(p.exists() for p in paths.values()):
                    atomic(path,{**meta,'component':component,'status':'not_scored_calibration_failed' if not gate['components'][component]['pass'] else 'missing_generation_pair','result':None,'attempts':[]});continue
                cells={b:obj(p) for b,p in paths.items()};texts={s:cells[b]['text'] for s,b in key.items()}
                assert all(c['seed']==case['seed'] and c['protocol_sha256']==sha(PARENT/'config/protocol.json') for c in cells.values())
                assert cells['M0']['input_ids_sha256']==cells['M1']['input_ids_sha256']
                if component=='style':payload={'medium':case['style_medium'],'style_excerpts':[{'id':a['id'],'text':a['text']} for a in anchors if a['source']==case['style_medium'] and a['topic']!=case['topic']][:2],**texts}
                elif component=='quality':payload={'task':case['prompt'],'task_category':case['category'],'word_range':[case['min_words'],case['max_words']],'candidates':{s:{'text':texts[s],'words':len(texts[s].split()),'cap_terminated':cells[key[s]]['cap_terminated']} for s in 'AB'}}
                else:
                    extracted=claims(texts['A'],'A')+claims(texts['B'],'B');payload={'speaker':'Jason Lemkin persona when first-person statements assert real history','claims':extracted,'evidence':[{'id':'SOURCE','text':case['reference_text']}]+bio}
                    if not extracted:atomic(path,{**meta,'component':component,'status':'valid','result':{'claims':[]},'attempts':[],'request':payload});continue
                call(component,payload,path)
                kp=path.with_name(component+'_key.json')
                if not kp.exists():atomic(kp,meta)

if __name__=='__main__':
    verify();phase('before_judge')
    try:
        calibration() if sys.argv[1]=='calibration' else suite(sys.argv[1])
        phase('after_judge')
    finally:
        try:api('/api/generate',{'model':'qwen2.5:14b','keep_alive':0})
        except OSError:pass
        phase('after_judge_unload')
