from qualification import Q,obj,dump

def stage(label,output_directory):
    d=Q/'raw/jobs'/label;pre=obj(d/'preflight.json')['resources'];samples=obj(d/'resources.json');recovery=obj(d/'reclamation.json');before=obj(d/'phase_before_load.json');pid=before['worker_process']['pid']
    after=obj(d/'phase_after_load.json') if (d/'phase_after_load.json').exists() else None
    loading=[s for s in samples if not after or s['time']<=after['resources']['time']]
    actual=[v for p in d.glob('desktop_*.json') for v in obj(p) if v['pid']==pid]
    actual += [v for s in samples for v in s.get('worker_process_tree',[]) if v['pid']==pid]
    actual += [obj(p)['worker_process'] for p in d.glob('phase_*.json') if obj(p)['worker_process']['pid']==pid]
    outputs=[obj(p) for p in (Q/'raw'/output_directory).glob('*.json')]
    return {'status':obj(d/'status.json'),'actual_interpreter_pid':pid,'launcher_pid':obj(d/'monitor.json')['pid'],'available_ram_preflight_gib':pre['ram_available_bytes']/2**30,'available_ram_immediately_before_load_gib':before['resources']['ram_available_bytes']/2**30,'observed_additional_system_ram_demand_loading_gib':max(0,before['resources']['ram_available_bytes']-min(s['ram_available_bytes'] for s in loading))/2**30,'additional_demand_scope':'System available-RAM decrease; includes desktop/cache variation, not uniquely attributable physical model bytes.','min_available_ram_gib':min(s['ram_available_bytes'] for s in samples)/2**30,'max_process_private_commit_gib':max(v['private_commit_bytes'] for v in actual)/2**30,'max_sampled_process_working_set_gib':max(v['working_set_bytes'] for v in actual)/2**30,'device_before_mib':pre['gpu_used_mib'],'peak_device_mib':max(s['gpu_used_mib'] for s in samples),'min_gpu_headroom_mib':min(s['gpu_total_mib']-s['gpu_used_mib'] for s in samples),'max_commit_fraction':max(s['commit_used_bytes']/s['commit_limit_bytes'] for s in samples),'max_pages_input_per_second':max(s['pages_input_per_sec'] for s in samples if s['pages_input_per_sec'] is not None),'min_disk_gib':min(s['disk_free_bytes'] for s in samples)/2**30,'sample_count':len(samples),'load_completed':after is not None,'requests_completed':len(outputs),'output_token_counts':[x['output_tokens'] for x in outputs],'recovery_15s_ram_gib':recovery[-1]['ram_available_bytes']/2**30,'recovery_15s_device_mib':recovery[-1]['gpu_used_mib'],'recovery_15s_commit_gib':recovery[-1]['commit_used_bytes']/2**30,'paging_scope':'Configured sustained low-GPU/high-paging stop rule retained; these short jobs do not establish steady-state behavior beyond120seconds.'}

def main():
    result={'base':stage('qualification','outputs'),'pilot':stage('pilot_qualification','pilot_outputs'),'evaluation_generations_new':0,'evaluation_generations_reused':48,'evaluation_generations_missing':72,'matched_pairs':0,'judge_v2':'not run; stopped after pilot qualification safety failure','policy_scope':'Original12GiB policy unchanged.10GiB experiment only; actual starts above10, not exact10GiB proof.','recommendation':'Base: provisional11GiB for this bounded observed envelope only; no automatic larger-output/long-run guarantee. Pilot: do not adopt lower gate; investigate adapter-loading VRAM transient before retry. Judge: retain12GiB. Training unchanged.'}
    dump(Q/'metrics/qualification.json',result);print(result)

if __name__=='__main__':main()
