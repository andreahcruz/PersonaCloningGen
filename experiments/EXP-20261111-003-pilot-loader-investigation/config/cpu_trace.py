"""Execute installed allocator arithmetic with metadata/fakes; no torch import/CUDA."""
import ast,collections,dataclasses,hashlib,json,math,struct
from pathlib import Path
R=Path(__file__).resolve().parents[1];REPO=R.parents[1]
Q=REPO/'experiments/EXP-20261111-002-generation-ram-qualification'
P=REPO/'experiments/EXP-20261110-011-calibrated-pilot-evaluation'
S=REPO/'host_finetune/.venv/Lib/site-packages'

def obj(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def header(p):
    with Path(p).open('rb') as f:n=struct.unpack('<Q',f.read(8))[0];return json.loads(f.read(n))

@dataclasses.dataclass(frozen=True)
class Device:
    name:str
    type:str='cuda'
    index:int=0

class Parameter:
    def __init__(self,shape,nbytes):self.shape=shape;self.nbytes=nbytes
    def numel(self):return math.prod(self.shape)
    def element_size(self):return self.nbytes//self.numel()

def run_metadata_fixture(params,unused_bytes=64*2**20):
    source=(S/'transformers/modeling_utils.py').read_text(encoding='utf-8');tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['get_total_byte_count','caching_allocator_warmup']]
    assert len(nodes)==2
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes],type_ignores=[]);ast.fix_missing_locations(module)
    allocations=[]
    class Cuda:
        def current_device(self):return 0
        def mem_get_info(self,index):return (7*2**30,16303*2**20)
        def memory_reserved(self,index):return 6*2**30+unused_bytes
        def memory_allocated(self,index):return 6*2**30
    class FakeTorch:
        cuda=Cuda();float16='float16'
        distributed=type('Distributed',(),{'is_available':staticmethod(lambda:False)})()
        def device(self,value):return Device(str(value))
        def empty(self,numel,**kwargs):allocations.append({'bytes':numel*2,'kwargs':{k:str(v) for k,v in kwargs.items()}});return object()
    torch=FakeTorch()
    model=type('MetadataModel',(),{'all_tied_weights_keys':{},'get_parameter_or_buffer':lambda self,k:params[k]})()
    env={'torch':torch,'defaultdict':collections.defaultdict,'is_accelerator_device':lambda d:True}
    exec(compile(module,'installed_allocator_arithmetic','exec'),env)
    mapping={k:'cuda:0' for k in params};total=env['get_total_byte_count'](model,{k:Device('cuda:0') for k in params},None)
    env['caching_allocator_warmup'](model,mapping,None)
    return {'metadata_bytes':sum(total.values()),'mock_temporary_allocation_bytes':sum(x['bytes'] for x in allocations),'calls':allocations,'scope':'Installed function arithmetic on checkpoint storage metadata with simulated64MiB unused cache; no CUDA, no tensor allocation, not a runtime reproduction.'}

def main():
    pins=obj(P/'config/pins.json');identity=obj(P/'config/model_identity.json')
    base=header(Path(pins['local_snapshot'])/'model.safetensors');adapter=header(Path(identity['adapter_path'])/'adapter_model.safetensors')
    def parameters(h,only_weight=False):
        return {k:Parameter(v['shape'],v['data_offsets'][1]-v['data_offsets'][0]) for k,v in h.items() if k!='__metadata__' and (not only_weight or k.endswith('.weight'))}
    bp=parameters(base,True);ap=parameters(adapter)
    results={'base_parameter_entries':len(bp),'adapter_entries':len(ap),'adapter_bytes':sum(p.nbytes for p in ap.values()),'full_parameter_warmup':run_metadata_fixture({**bp,**ap}),'adapter_only_counterfactual':run_metadata_fixture(ap),'limitations':['Checkpoint storage metadata approximates live parameter storage; live devices/dtypes/quantizer metadata not captured in failed worker.','Simulation demonstrates code behavior and scale, not proof this exact function/memory state caused the historical peak.','Do not disable or patch allocator warmup in this investigation.']}
    dump(R/'metrics/cpu_allocator_trace.json',results)
    files=['transformers/integrations/peft.py','transformers/modeling_utils.py','peft/mapping.py','peft/tuners/tuners_utils.py','unsloth/models/loader.py','unsloth/models/llama.py']
    dump(R/'raw/installed_source_identities.json',{f:hashlib.sha256((S/f).read_bytes()).hexdigest() for f in files})
    print(results)

if __name__=='__main__':main()
