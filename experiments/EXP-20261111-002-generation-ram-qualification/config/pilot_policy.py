"""Versioned workload gates. Original frozen v1 files remain unchanged."""
from qualification import Q as R,obj
P=obj(R/'config/pilot_resource_policy.json')

def check(r,workload,startup=False):
    assert workload in P['startup_ram_gib']
    reasons=[]
    ram=P['startup_ram_gib'][workload] if startup else P['runtime_ram_gib']
    if r['ram_available_bytes']<ram*2**30:reasons.append(f'RAM below {ram} GiB')
    if r['gpu_total_mib']-r['gpu_used_mib']<P['gpu_headroom_mib']:reasons.append('GPU headroom below 1.5 GiB')
    if r['commit_used_bytes']>=P['commit_fraction_max_exclusive']*r['commit_limit_bytes']:reasons.append('commit at/above 90%')
    reserve=sum(P[k] for k in ['output_reserve_bytes','temporary_cache_reserve_bytes','telemetry_reserve_bytes'])
    if r['disk_free_bytes']<P['disk_floor_bytes']+(reserve if startup else 0):reasons.append('insufficient disk floor plus output/temp/log reserve')
    return reasons
