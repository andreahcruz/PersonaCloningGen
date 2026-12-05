import hashlib,json,random,sys,urllib.request
from common import R,obj,read,dump,atomic,sha,cell_path
from judge_contract import STYLE,QUALITY,FACTS,validate,claims
SYSTEMS={'style':STYLE,'quality':QUALITY,'facts':FACTS}
def api(path,payload=None):
    request=urllib.request.Request('http://127.0.0.1:11434'+path,data=None if payload is None else json.dumps(payload).encode('utf-8'),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=300) as f:return json.loads(f.read().decode('utf-8'))
def identity():
    p=obj(R/'config/protocol.json')['judge'];m=next(x for x in api('/api/tags')['models'] if x['name']==p['model']);assert m['digest']==p['digest'];return m
def call(component,payload,path):
    if path.exists():return obj(path)
    p=obj(R/'config/protocol.json')['judge'];attempts=[];value=None
    for i in range(p['attempts']):
        identity()
        messages=[{'role':'system','content':SYSTEMS[component]},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}]
        try:
            response=api('/api/chat',{'model':p['model'],'stream':False,'format':'json','keep_alive':300,'options':{'seed':298,'temperature':0,'num_ctx':16384,'num_predict':1536 if component=='facts' else 512},'messages':messages})
            parsed=json.loads(response['message']['content']);validate(component,parsed,payload)
        except (OSError,KeyError,TypeError,ValueError,AssertionError) as exc:
            attempts.append({'attempt':i+1,'error':repr(exc),'response':locals().get('response')})
        else:attempts.append({'attempt':i+1,'response':response,'valid':True});value=parsed;break
    record={'component':component,'status':'valid' if value is not None else 'invalid','result':value,'attempts':attempts,'request':payload,'system_sha256':hashlib.sha256(SYSTEMS[component].encode()).hexdigest(),'protocol_sha256':sha(R/'config/protocol.json'),'judge_digest':p['digest']}
    atomic(path,record);return record
def run_calibration():
    for f in obj(R/'config/calibration.json'):
        call(f['component'],f['payload'],R/'raw/calibration'/f"{f['id']}.json")
def run_suite(category):
    gate=obj(R/'metrics/calibration_gate.json');anchors=obj(R/'config/style_anchors.json');bio=obj(R/'config/bio_evidence.json')
    for case in read(R/'config/suite.jsonl'):
        if case['category']!=category:continue
        for mode in ['fixed','completion']:
            if mode=='completion' and case['completion_budget'] is None:continue
            cells={b:obj(cell_path(mode,b,case['id'])) for b in ['M0','M1']};order=['M0','M1'];random.Random(case['seed']+int(mode=='completion')).shuffle(order);key=dict(zip('AB',order));texts={s:cells[b]['text'] for s,b in key.items()};meta={'case_id':case['id'],'family_id':case['group_id'],'mode':mode,'anonymous_key':key}
            for component in ['style','quality','facts']:
                path=R/'raw/scores'/mode/case['id']/f'{component}.json'
                if path.exists():continue
                if not gate['components'][component]['pass']:
                    atomic(path,{**meta,'component':component,'status':'not_scored_calibration_failed','result':None,'attempts':[]});continue
                if component=='style':
                    refs=[{'id':a['id'],'text':a['text']} for a in anchors if a['source']==case['style_medium'] and a['topic']!=case['topic']][:2];assert len(refs)==2
                    payload={'medium':case['style_medium'],'style_excerpts':refs,'A':texts['A'],'B':texts['B']}
                elif component=='quality':payload={'task':case['prompt'],'task_category':case['category'],'word_range':[case['min_words'],case['max_words']],'candidates':{s:{'text':texts[s],'words':len(texts[s].split()),'cap_terminated':cells[key[s]]['cap_terminated']} for s in 'AB'}}
                else:
                    extracted=claims(texts['A'],'A')+claims(texts['B'],'B');payload={'speaker':'Jason Lemkin persona when first-person statements assert real history','claims':extracted,'evidence':[{'id':'SOURCE','text':case['reference_text']}]+bio}
                    if not extracted:
                        atomic(path,{**meta,'component':component,'status':'valid','result':{'claims':[]},'attempts':[],'request':payload});continue
                record=call(component,payload,path)
                # Attach metadata in a distinct file; completed raw call remains immutable.
                atomic(path.with_name(component+'_key.json'),meta)
if __name__=='__main__':
    try:
        if sys.argv[1]=='calibration':run_calibration()
        else:run_suite(sys.argv[1])
    finally:
        try:api('/api/generate',{'model':'qwen2.5:14b','keep_alive':0})
        except OSError:pass
