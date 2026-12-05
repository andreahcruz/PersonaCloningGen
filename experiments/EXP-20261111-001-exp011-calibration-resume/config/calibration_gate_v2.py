from continuation import V as R,obj,dump
def main():
    fixtures=obj(R/'config/calibration_v2.json');results=[]
    for f in fixtures:
        p=R/'raw/calibration'/f"{f['id']}.json";r=obj(p) if p.exists() else {'status':'missing','result':None};passed=False;observed=None
        if r['status']=='valid':
            v=r['result'];e=f['expect'];kind=e['kind']
            if kind=='fact_label':observed=v['claims'][0]['label'];passed=observed==e['label']
            elif kind in ['style_order','coherence_order','topic_order']:
                dim={'style_order':'author_style','coherence_order':'coherence','topic_order':'topic_relevance'}[kind];better=e['better'];worse='B' if better=='A' else 'A';observed=v[better][dim]-v[worse][dim];passed=observed>=e['min_difference']
            else:
                dim='author_style' if kind=='style_invariance' else 'coherence';observed=abs(v['A'][dim]-v['B'][dim]);passed=observed<=e['max_difference']
        results.append({'id':f['id'],'component':f['component'],'kind':f['expect']['kind'],'valid':r['status']=='valid','pass':passed,'observed':observed,'expect':f['expect']})
    components={}
    for c in ['style','quality','facts']:
        rows=[r for r in results if r['component']==c];valid=sum(r['valid'] for r in rows)/len(rows);bykind={k:[x for x in rows if x['kind']==k] for k in {r['kind'] for r in rows}}
        ok=valid>=.95
        for k,group in bykind.items():
            threshold=.75 if k in ['style_order','coherence_order'] else 1.0
            ok=ok and sum(x['pass'] for x in group)/len(group)>=threshold
        components[c]={'pass':ok,'valid_fraction':valid,'correct_controls':sum(x['pass'] for x in rows),'controls':len(rows)}
    dump(R/'metrics/calibration_gate_v2.json',{'components':components,'all_pass':all(x['pass'] for x in components.values()),'controls':results,'label_scope':'Agent-reviewed functional controls; no independent human-rating validation.','action':'Full-suite components failing calibration are explicitly not scored; generations/diagnostics still run. Never tune these thresholds from model outputs.'})
    print(components)
if __name__=='__main__':main()
