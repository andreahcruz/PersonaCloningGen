import os,sys,subprocess,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'}
worker="import sys,json; print(chr(0x1f9a5)+' Worker UTF-8 success'); print(json.dumps({'stdout':sys.stdout.encoding,'stderr':sys.stderr.encoding,'utf8_mode':sys.flags.utf8_mode}))"
supervisor="import os,sys,subprocess; print(chr(0x1f9a5)+' Supervisor UTF-8 success',flush=True); r=subprocess.run([sys.executable,'-c',"+repr(worker)+"],stdout=sys.stdout,stderr=sys.stderr,env=os.environ.copy());sys.exit(r.returncode)"
with (R/'raw/utf8_subprocess.log').open('wb') as f:r=subprocess.run([sys.executable,'-c',supervisor],env=env,stdout=f,stderr=subprocess.STDOUT)
text=(R/'raw/utf8_subprocess.log').read_text(encoding='utf-8');assert r.returncode==0 and text.count(chr(0x1f9a5))==2 and '"utf8_mode": 1' in text
# CPU collation inspection only; no Unsloth import or model.
import torch
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
example={'input_ids':[10,11,12,13,14],'labels':[-100,-100,12,13,14]}
c=DataCollatorForLanguageModeling(pad_token_id=0,padding_free=True)
b=c([example]);assert b['input_ids'].tolist()==[[10,11,12,13,14]];assert b['labels'].tolist()==[[-100,-100,12,13,14]];assert b['position_ids'].tolist()==[[0,1,2,3,4]];assert 'attention_mask' not in b
b2=c([example,example]);assert b2['position_ids'].tolist()==[[0,1,2,3,4,0,1,2,3,4]];assert b2['labels'][0,5].item()==-100
(R/'raw/cpu_encoding_collation.json').write_text(json.dumps({'two_process_utf8_redirect':'PASS','single_sequence_token_order_labels_positions':'PASS','multi_sequence_position_reset':'PASS','gpu_attention_isolation':'not inferred from CPU collation; actual run uses one document per microbatch'},indent=2))
print('UTF-8 supervisor/worker and CPU collation checks PASS')
