"""Fail-closed acceptance review; proposed exposure is not executed exposure."""
import collections,json,math,random,re,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'config'))
from prepare import read,dump,jsonl,sha,stats,key

def plan(rows,steps=250):
    pools={name:sorted([r for r in rows if (r['task']==name if name!='linkedin' and name!='x' else r['task']=='complete_short' and r['source']==name)],key=key) for name in ['complete_article','opening','continuation','linkedin','x']}
    # 80 visits exactly express 40/25/20/15 and 30/70 inside short posts.
    cycle=['complete_article']*32+['linkedin']*6+['x']*14+['opening']*16+['continuation']*12
    rng=random.Random(298);schedule=[];positions=collections.Counter();orders={}
    for _ in range(steps*16//80):
        tasks=cycle.copy();rng.shuffle(tasks)
        block=[]
        for t in tasks:
            pos=positions[t];pool=pools[t]
            if pos%len(pool)==0:
                orders[t]=pool.copy();rng.shuffle(orders[t])
            row=orders[t][pos%len(pool)];positions[t]+=1
            block.append({'row_id':row['id'],'source_document_id':row['source_document_id'],'group_id':row['group_id'],'task':row['task'],'source':row['source'],'tokens':row['tokens'],'supervised_tokens':row['supervised_tokens'],'pool':t,'pool_cycle':pos//len(pool)})
        # Local length ordering preserves the chosen identities/proportions.
        # No reordering across a pool-cycle boundary: no premature repeats.
        # With microbatch 1 there is no pad saving; this is only shape locality.
        schedule.extend(block)
    return pools,schedule

def main():
    assert not (R/'metrics/gates.json').exists(), 'preserve completed gate review'
    rows=read(R/'config/task_pool.jsonl');docs=read(R/'config/documents.jsonl')
    pools,schedule=plan(rows)
    jsonl(R/'config/proposed_exposure_plan.jsonl',schedule)
    counts=collections.Counter(x['pool'] for x in schedule)
    expected={t:{'available_examples':len(pool),'planned_examples':counts[t],
      'expected_supervised_tokens':counts[t]*sum(x['supervised_tokens'] for x in pool)/len(pool),
      'expected_linear_compute_proxy':counts[t]*sum(x['tokens'] for x in pool)/len(pool),
      'expected_attention_compute_proxy':counts[t]*sum(x['tokens']**2 for x in pool)/len(pool),
      'expected_unique_examples':min(counts[t],len(pool)),
      'min_max_visits_per_example':[counts[t]//len(pool),math.ceil(counts[t]/len(pool))]} for t,pool in pools.items()}
    for metric in ['expected_supervised_tokens','expected_linear_compute_proxy','expected_attention_compute_proxy']:
        total=sum(x[metric] for x in expected.values())
        for x in expected.values():x[metric+'_share']=x[metric]/total
    visits=collections.Counter(x['source_document_id'] for x in schedule)
    family_visits=collections.Counter(x['group_id'] for x in schedule)
    expected_family_coverage=0.0
    for gid in {r['group_id'] for r in rows}:
        miss=1.0
        for t,pool in pools.items():
            n=len(pool);k=sum(r['group_id']==gid for r in pool);draw=min(counts[t],n)
            if not k:continue
            miss*=0 if draw>n-k else math.exp(sum(math.log((n-draw-j)/(n-j)) for j in range(k)))
        expected_family_coverage+=1-miss
    collisions=[]
    for d in docs:
        match=re.search(r'(?i)20vc\s*x\s*saastr|collaboration with|(?:harry stebbings|rory o.driscoll)',d['title']+'\n'+d['body'][:350])
        if match:collisions.append({k:d[k] for k in ['id','source_file','source_line','group_id','split','body_sha256','title']}|{'matched':match.group(),'source_excerpt':d['body'][:350],'disposition':'requires exclusion or attribution review; not established sole-author text'})
    jsonl(R/'raw/authorship_gate_findings.jsonl',collisions)
    report={'status':'FAIL_STOP_BEFORE_TRAINING','planned_optimizer_steps':250,'planned_example_visits':4000,'actual_optimizer_steps':0,'actual_example_visits':0,'expected_by_pool':expected,
      'expected_unique_families':expected_family_coverage,'seed298_plan_unique_documents':len(visits),'seed298_plan_unique_families':len(family_visits),'seed298_plan_source_document_visits':stats(list(visits.values())),
      'highest_exposure_documents':visits.most_common(15),'source_exposure':dict(collections.Counter(x['source'] for x in schedule)),
      'loss_normalization':{'status':'NOT_VERIFIED_ON_ACTUAL_TRAINER','intended':'mean supervised-token loss over each 16-example accumulation window','token_normalization_risk':'Long articles dominate token mass; at microbatch-average normalization task mass instead follows example share. Installed fixed_cross_entropy divides by num_items_in_batch when supplied; actual Unsloth invocation and accumulation scaling still need execution-level verification.','no_claim':'Neither normalization path was exercised by a model in this experiment.'},
      'compute_proxy_limit':'Linear chat-token sum and quadratic attention sum are workload proxies, not measured time or cuDNN memory shares.',
      'mixture_review':'SEVERE: paragraph-only derived builder yields only 7 openings/7 continuations, causing >85 visits per derived example. Proposed plan is rejected, not executable training authorization.',
      'smallest_correction':'Retain provisional 40/25/20/15 weights; repair derived boundaries to recognize sentence-final single-newline paragraphs, strengthen collaboration attribution exclusion, then re-audit counts and exposure. Do not infer revised weights from this faulty task pool.'}
    dump(R/'metrics/weighting.json',report)
    resources=json.loads((R/'raw/resource_preflight.json').read_text())
    gates={'status':'FAIL_STOP_BEFORE_TRAINING','training_started':False,'gates':[
       {'id':1,'name':'family and near-duplicate split isolation','status':'PASS_CPU','evidence':'original ownership retained; all admitted candidates checked against every cleaned written record at cosine>=0.80 plus exact normalized equality; unknown ownership matches excluded'},
       {'id':2,'name':'source authorship','status':'FAIL','evidence':f'{len(collisions)} admitted candidate records match collaboration/other-host indicators; blog:17 explicitly names three collaborators. Unknown bylines alone are a disclosed limitation; explicit collaboration is a separate exclusion problem.'},
       {'id':3,'name':'complete target preservation','status':'PENDING_CPU_TEST','evidence':'candidate complete targets copy source bytes; canonical body roundtrip excludes surrounding whitespace only'},
       {'id':4,'name':'opening and continuation labeling','status':'FAIL_PREPARATION_COVERAGE','evidence':'historical templates present, but double-newline-only boundary detection produced 7 pairs; adequate natural sentence-boundary construction not implemented'},
       {'id':5,'name':'canonical tokenization','status':'PASS_CPU','evidence':'all prepared task rows pass canonical IDs/BOS/target/EOT/capacity checks'},
       {'id':6,'name':'actual assistant labels and EOT','status':'PENDING_CPU_TEST','evidence':'installed preparation/masking/collator check pending; no CUDA batch executed'},
       {'id':7,'name':'no unintended truncation','status':'PASS_CPU','evidence':'zero canonical/capacity task failures; no truncation performed'},
       {'id':8,'name':'loss normalization','status':'NOT_RUN','evidence':'actual model accumulation normalization unverified'},
       {'id':9,'name':'deterministic sampling and provenance','status':'PENDING_CPU_TEST','evidence':'seed298 proposed plan only; severe exposure imbalance prevents freeze for execution'},
       {'id':10,'name':'disk and recovery storage','status':'NOT_CLEARED','evidence':f"{resources['disk_free_bytes']/1024**3:.3f} GiB free; retention-specific checkpoint plus recovery estimate not verified"},
       {'id':11,'name':'training resources and monitor','status':'FAIL_STARTUP_RAM','evidence':f"{resources['ram_available_bytes']/1024**3:.3f} GiB available; inherited training startup minimum16GiB. Counter call works outside sandbox; first paging sample is initialization, not monitor qualification."}],
       'unexecuted':['GPU model loading','fresh adapter creation','optimizer updates','training checkpoint save/reload','generation','prospective live judge calibration','persona/writing-quality scoring'],
       'stop_rule':'User requires stop before training on correctness failure. No retry, candidate revision or GPU run after this acceptance review.'}
    dump(R/'metrics/gates.json',gates)
    dump(R/'raw/planned_document_exposure.json',dict(visits))
    print(json.dumps({'gates':gates,'weighting':report},indent=2))
if __name__=='__main__':main()
