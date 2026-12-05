"""WDDM lists desktop graphics in compute queries; classify actual model workers."""
from pathlib import PureWindowsPath

def model_worker(info):
    name=(info.get('name') or '').lower()
    args=[str(x).lower() for x in (info.get('cmdline') or [])]
    return ('python' in name or name in {'llama-server.exe','llama-cli.exe','vllm.exe'} or
            (name=='ollama.exe' and any(x in {'runner','run'} for x in args[1:])))

def gpu_model_workers(output):
    rows=[]
    for line in output.splitlines():
        if ',' not in line:continue
        pid,name=line.split(',',1)
        if model_worker({'name':PureWindowsPath(name.strip()).name}):rows.append(line)
    return rows
