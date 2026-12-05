"""Render registered measured results; preserve explicit missing quality channels."""
from execution import E,V,PARENT,obj,read,cell_path

def fmt_effect(effect):
    if effect is None:return 'unavailable'
    lo,hi=effect['ci95'];return f"{effect['paired_mean']:+.3f}, descriptive95% CI [{lo:+.3f},{hi:+.3f}], n={effect['families']}families"

def main():
    result=obj(E/'metrics/results.json');extra=obj(E/'metrics/additional_results.json');gate=obj(V/'metrics/calibration_gate_v2.json');cases=read(PARENT/'config/suite.jsonl')
    lines=['# EXP011 — Calibrated paired evaluation completion','',f"Generation status: **{result['generation_cells']}/120 cells**, {len(result['missing_generations'])}missing, across{result['families']}original-test families. Completion-aware cases reuse12ofthosefamilies. Model weights and the frozen suite remain unchanged. No training.",'','## Decision','', '**D — Validate the quality channel before making a scaling decision.** Style and factual channels passed the frozen functional calibration; quality did not. A paired style result can inform the persona question, but it cannot establish better overall writing or coherent endings without reliable quality coverage. Do not scale full-document training from validation loss or terminal tokens alone.','', '## Calibration and score coverage','']
    coverage=obj(E/'metrics/integrity.json')['score_status']
    missing_scoring=sum(coverage.get(c+':missing',0) for c in ['style','facts'])
    if missing_scoring:
        lines[2:2]=['**SCORING INCOMPLETE:** '+str(missing_scoring)+' passing-channel records remain absent. Complete-case estimates below are provisional and category coverage is uneven; do not interpret them as a completed full-suite result.','']
    else:
        lines[2:2]=['All expected score slots are accounted for, including exhausted invalids and intentionally unscored quality records. Missing judge values are never imputed as zero.','']
    lines += ['', 'Reconciliation preserved the original scoring attempt stopped by the4GiB disk floor. The first continuation was blocked at11.98GiB startup RAM; a subsequent continuation stopped at the4GiB runtime-RAM floor. Every new attempt uses a distinct label and skips existing records, including exhausted invalids. The attempts and any later successful continuation are listed in the resource evidence below.','']
    for name,c in gate['components'].items():lines.append(f"- {name}: {'PASS' if c['pass'] else 'FAIL'}; {c['correct_controls']}/{c['controls']}controls passed, {c['valid_fraction']:.1%}schema-valid.")
    lines+=['', 'The explicit ending enum/structured-output interface worked on the pinned Qwen2.5:14B digest. The failed quality control is quality_topic_1: after swapping candidates, the judge rated AI-workflow advice and customer-retention advice equally relevant to a retention task. The frozen required relevance gap was not met. Quality was not scored on the suite; its missingness is preserved rather than silently discarded.','', 'Style passing the original length fixture does not resolve its construct-validity concern: added content also adds rhetorical features. Calibration controls are agent-reviewed, not independent human ratings. Factual controls distinguish advice from unsupported asserted events, but a small control set does not establish factual accuracy on all outputs. V2 scores remain separate from historical instruction-judge.v3/EXP010 scores.','',f"Full-suite records: {result['judge_status_counts']}. Invalid-attempt count among scored pairs: {result['judge_invalid_attempts_full_suite']}. Raw requests, responses, schema failures and retries remain in the EXP001 v2namespace.",'', '## Paired style and generation diagnostics','']
    for mode in ['fixed','completion']:
        lines += ['',f'### {mode} budget','']
        for category,arms in result['aggregates'][mode].items():
            if not all(arms[a].get('n') for a in ['base','adapter']):continue
            b,a=arms['base'],arms['adapter'];style=result['primary_scores'][mode][category]['author_style']
            scores='unavailable' if style['n']==0 else f"base{style['base']:.3f},pilot{style['adapter']:.3f}; pilot-minus-base {fmt_effect(style['effect'])}"
            lines.append(f"- {category}: style {scores}. Base/pilot mean words{b['mean_words']:.1f}/{a['mean_words']:.1f}; cap hits{b['cap_hits']}/{a['cap_hits']} of{b['n']}/{a['n']}; EOS/EOT stops{b['terminal_outputs']}/{a['terminal_outputs']}; word-range compliance{b['word_range_passes']}/{a['word_range_passes']}; repeated4gram fractions{b['mean_repeated_4gram_fraction']:.4f}/{a['mean_repeated_4gram_fraction']:.4f}.")
        effects=result['paired_diagnostics'][mode].get('all',{})
        if effects:
            lines += ['', 'All-family paired diagnostic differences (pilot minus base):']
            for metric in ['words','cap','terminal','within_word_range','repeated_4gram_fraction']:lines.append(f"- {metric}: {fmt_effect(effects[metric])}.")
        style=result['primary_scores'][mode].get('all',{}).get('author_style')
        if style:
            lines += ['',f"Prespecified length-adjusted style sensitivity: {style['length_sensitivity']}. This is post-treatment sensitivity, not a causal correction.",f"Terminal/uncapped selected-subset and broad-topic sensitivity: {extra['style_sensitivity'][mode]}."]
    lines+=['', 'Coherence/organization, topic relevance and scored instruction adherence have **no calibrated full-suite values**. Their model means, paired effects and intervals are unavailable. Word-range compliance is a deterministic format diagnostic, not a substitute for these ratings. EOS/EOT is a natural generation stop, not proof of a coherent conclusion; a cap hit does not prove that more tokens would improve intrinsic coherence. Repetition uses exact repeated4grams and can count legitimate reused phrases.','', '## Factual support and personal claims','']
    lines += ['**Semantic reliability limitation:** post-hoc agent spot-checks found numeric advice and hypothetical recommendations labeled unverifiable even though the reasons describe advice/hypotheticals. The frozen rubric calls such language not_applicable. Thus formal9/9control success did not ensure semantic transfer. Raw labels and computed summaries below remain unchanged, but they are judge-classification counts, not validated factual accuracy or true unsupported-biography rates. See raw/factual_semantic_spotcheck.json; this selected check is not an independent or random accuracy audit.','']
    for mode,categories in extra['facts'].items():
        lines += ['',f'### {mode} factual diagnostics','']
        for category,arms in categories.items():
            for arm,row in arms.items():lines.append(f"- {category}/{arm}: {row['n_outputs']}valid outputs, {row['claims_reviewed']}ranked sentences classified; labels{row['labels']}; any contradicted{row['any_contradicted']},any unverifiable{row['any_unverifiable']},first-person unverifiable flag{row['any_first_person_unverifiable']}outputs.")
        if 'all' in extra['paired_factual_output_rates'][mode]:
            lines += ['', 'Paired output-rate differences (pilot minus base):']
            for metric,effect in extra['paired_factual_output_rates'][mode]['all'].items():lines.append(f"- {metric}: {fmt_effect(effect)}.")
    lines+=['', 'These labels are source-relative and limited to up to8deterministically ranked candidate sentences/output. The extraction is not exhaustive; first-person flags are lexical and do not necessarily assert biography. Source absence means unverifiable, not false. Supported/contradicted require evidence IDs. Factual support is analyzed separately and never deducted from the style score. Claim text, evidence references and judge reasons are retained in metrics/factual_claims.json. Independent manual verification is still needed for strong factual claims.','', '## Completion allowance and uncertainty','',f"Difference-in-differences in paired scores across allowances: {extra['allowance_score_difference_in_differences']}."]
    prefix=extra['actual_prefix_comparisons']
    lines += [f"Measured token-prefix matches: {sum(x['prefix_equal'] for x in prefix)}/{len(prefix)}; identical full token sequences{sum(x['full_tokens_equal'] for x in prefix)}/{len(prefix)}. Same seeds/budgets do not justify assuming identical trajectories; actual IDs were compared.",'', 'Primary analyses use source-family pairing and10,000seeded family-bootstrap resamples. Modes are separate; the12completion families are not new independent observations. Per-category n8is exploratory and intervals are not multiple-comparison-corrected. An interval containing zero is not evidence of equivalence. Uncertainty conditions on these prompts, seeds and judge; it does not include unknown human-judge disagreement. Topic-generalization uses relative lexical novelty, not proof of semantic or pretraining independence.','', '## Resource execution','']
    for job in result['resources']:
        if not job['samples']:continue
        lines.append(f"- {job['job']}: {job['status']['status']}; sampled device peak{job['peak_device_mib']/1024:.2f}GiB,minRAM{job['min_ram_gib']:.2f}GiB,maxcommit{job['max_commit_fraction']:.1%},mindisk{job['min_disk_gib']:.2f}GiB,wall{job['status'].get('elapsed_seconds',0):.1f}s.")
    lines+=['', 'Full jobs retain the12GiB startup policy; the short10GiB resource tests were not generalized. Every job has fresh preflight,512MiB predictive margin above the1536MiB GPU floor,4GiB runtime RAM,commit<90%,paging/disk checks and30minute timeout. The pilot loader remains unchanged, including allocator warm-up. One pilot residency spans pending fixed and completion cells. The base fixed outputs are reused; only its missing completion cells are generated. Resource-only probes are not evaluation cells. Logs include actual-interpreter descendants, allocated/reserved stage counters, device-wide samples and recovery. Sampling can miss transients; short warm-up paging spikes are distinguished from the configured sustained-degradation rule.','', '## Limitations, examples and next work','', 'examples.md includes deterministic first-case-per-category paired outputs and selected factual flags with explicit selection labels. Any accompanying agent observations are descriptive, not independent human ratings or extra scored metrics. Historical relabel findings remain useful within their original tasks; training exposure/source mix/instructions differ from the384document/24step pilot, so document length alone is not isolated. See the parent historical_comparison.md.','', 'Before further full-document training, repair and prospectively validate the quality channel, including counterbalanced relevance controls and independent human persona/coherence checks. Reuse these generated outputs under a separately versioned calibrated judge instead of generating them again. Investigate source-grounded personal-claim handling if the retained evidence supports that concern. No training, dependencies, deployment or commit follows automatically.','', '## Evidence','', '- EXP001/config/revision.json and original EXP011/config/frozen.json: unchanged scientific inputs and v2contract.','- EXP001/raw/calibration and metrics/calibration_gate_v2.json:24controls,raw attempts and strict gates.','- Original EXP011/raw/generations/fixed/M1 plus EXP001/raw/generations: all paired generation cells.','- EXP001/raw/scores: versioned anonymous scores and explicit missing quality.','- metrics/results.json,additional_results.json,paired_scores.json,factual_claims.json: analysis and traceable claims.','- metrics/integrity.json,preservation.json and raw final check records: completed keys,provenance and preservation.','']
    changes=result['completion_changes']
    matched={arm:{'fixed_cap':sum(x['fixed_cap'] for x in changes if x['arm']==arm),'completion_cap':sum(x['extended_cap'] for x in changes if x['arm']==arm)} for arm in ['base','adapter']}
    lines += ['', 'Matched12-family cap comparison: '+str(matched)+'. Compare these same families rather than comparing all48fixed cases directly with the12completion cases.','']
    (E/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    examples=['# Representative paired outputs','','Deterministic first frozen case per category; not selected by score. Factual flags below are selected as first lexicographic case/claim per arm, not exhaustive or independently human-validated.','']
    for category in sorted({c['category'] for c in cases}):
        case=next(x for x in cases if x['category']==category);examples += [f"## {case['id']}",'',case['prompt'],'']
        for mode in ['fixed','completion']:
            if case[mode+'_budget'] is None:continue
            for blind,arm in [('M1','base'),('M0','pilot')]:
                p=cell_path(mode,blind,case['id'])
                if p.exists():
                    c=obj(p);examples += [f'### {arm} / {mode}','',f"{c['output_tokens']}/{c['budget']}new tokens;stop{c['stop_reason']}.",'',c['text'],'']
    examples += ['## Illustrative first-person unverifiable flags','']
    claims=obj(E/'metrics/factual_claims.json')
    for arm in ['base','adapter']:
        flagged=sorted([x for x in claims if x['arm']==arm and x['mode']=='fixed' and x['first_person_flag'] and x['label']=='unverifiable'],key=lambda x:(x['case_id'],x['id']))[:3]
        for c in flagged:examples += [f"- {arm}/{c['case_id']}/{c['id']}: {c['text']} Judge reason: {c['reason']}"]
    review=obj(E/'raw/qualitative_review.json')
    examples += ['', '## Agent descriptive observations', '', review['review_scope'], '']
    examples += [f"- {x['case_id']}: {x['observation']}" for x in review['examples']]
    (E/'examples.md').write_text('\n'.join(examples)+'\n',encoding='utf-8')

if __name__=='__main__':main()
