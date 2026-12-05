from execution import E,obj,dump

def main():
    results=[]
    for directory in sorted((E/'raw/jobs').iterdir()):
        if not (directory/'status.json').exists():continue
        samples=obj(directory/'resources.json') if (directory/'resources.json').exists() else []
        pre=obj(directory/'preflight.json');status=obj(directory/'status.json');rec=obj(directory/'reclamation.json') if (directory/'reclamation.json').exists() else []
        load=obj(directory/'phase_after_load.json') if (directory/'phase_after_load.json').exists() else None
        before=obj(directory/'phase_before_load.json') if (directory/'phase_before_load.json').exists() else None
        during=[s for s in samples if load is None or s['time']<=load['resources']['time']]
        processes=[p for s in samples for p in s.get('worker_process_tree',[]) if 'private_commit_bytes' in p]
        cuda={p.stem:obj(p).get('cuda') for p in directory.glob('loader_*.json')}
        results.append({'job':directory.name,'status':status,'preflight_resources':pre['resources'],'predicted_headroom_mib':pre.get('predicted_headroom_mib'),'peak_device_mib':max((s['gpu_used_mib'] for s in samples),default=None),'min_gpu_headroom_mib':min((s['gpu_total_mib']-s['gpu_used_mib'] for s in samples),default=None),'min_ram_gib':min((s['ram_available_bytes']/2**30 for s in samples),default=None),'max_worker_tree_private_commit_gib':max(((p['private_commit_bytes'] or 0)/2**30 for p in processes),default=None),'max_worker_tree_working_set_gib':max((p['working_set_bytes']/2**30 for p in processes),default=None),'load_window_peak_device_mib':max((s['gpu_used_mib'] for s in during),default=None) if load else None,'cuda_loader_stages':cuda,'recovery_last':rec[-1] if rec else None,'scope':'Sampled device/system metrics. Worker-tree memory is generation interpreter or judge HTTP client, not the external Ollama runner.'})
    dump(E/'metrics/resource_details.json',results)

if __name__=='__main__':main()
