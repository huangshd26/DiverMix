"""Offline whole-cache preparation, provenance audit and calibration baseline.

No network/backend/model imports are used to obtain any new scores or outputs.
Historical scores are only counted against proposed ceilings, never reused as
v4 scores or transformed into fictitious v4 generation results.
"""
import collections
import csv
import json
from pathlib import Path
import statistics

from jev_dpp_request_fit_v4 import CONFIG, VERSION, RUBRIC_ID, prepare_score_inputs
from jev_request_semantics_v4 import validate_semantics
from jev_semantic_backend import ContextBudget
from jev_semantic_router import digest, file_sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/jev_request_fit_v4_preparation'
SOURCE = ROOT/'reports/choice_dpp_request_fit_v3_1200_crn'


def read(p): return json.loads(p.read_text())
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def check_spans(text,value):
    if isinstance(value,dict):
        if set(('start','end','text')) <= value.keys():
            a,b=value['start'],value['end']
            assert type(a) is int and type(b) is int and 0<=a<b<=len(text)
            assert text[a:b]==value['text']
        for v in value.values(): check_spans(text,v)
    elif isinstance(value,list):
        for v in value: check_spans(text,v)


def main():
    if (OUT/'audit.json').exists(): raise ValueError('Preparation already frozen; use a new output version')
    pins=read(OUT/'historical_pins.json')
    for name,sha in pins.items(): assert file_sha(ROOT/name)==sha,name
    sources={str(p.relative_to(ROOT)):file_sha(p) for p in [SOURCE/n for n in
        ['requests.json','cards.json','selections.json','mapping.json','original_partitions.json','mixtures.json']]}
    csvpath=ROOT/'reports/jev_request_fit_v3_case_comparison_v1/request_diagnostics.csv'
    sources[str(csvpath.relative_to(ROOT))]=file_sha(csvpath)
    requests=read(SOURCE/'requests.json');cards=read(SOURCE/'cards.json');ss=read(SOURCE/'selections.json')
    old=read(SOURCE/'mixtures.json');mapping=read(SOURCE/'mapping.json');partitions=read(SOURCE/'original_partitions.json')
    targets={(task,index):ids[index] for task,ids in mapping.items() for index in range(len(ids))}
    example_ids={targets[t,i] for t,i in [('bbh.navigate',15),('qasc.default',7),('dbpedia_14.dbpedia_14',16),
        ('amazon_polarity.amazon_polarity',20),('bbh.web_of_lies',0),('quoref.default',36)]}
    budget=ContextBudget(ROOT/'models/Llama-3.1-8B/tokenizer.json')
    contracts={};manifest={};examples=[];caps=collections.Counter();ops=collections.Counter();reasons=collections.Counter()
    outside=0;count=0;max_reserved=0;all_capped_one=0;dev=0
    for r in requests:
        rid=r['request_id'];ids=ss[rid]['expert_ids']
        contract,matches,calls=prepare_score_inputs(r['request'],ids,cards)
        validate_semantics(r['request'],contract);check_spans(r['request'],contract)
        contracts[rid]=contract;ops.update(contract['operations']);dev+=partitions[rid]=='development'
        all_capped_one+=all(m['maximum_score']==1 for m in matches.values())
        manifest[rid]={}
        assert ids==old[rid]['expert_ids'] and len(ids)==ss[rid]['k']
        for eid,payload in calls.items():
            evidence=matches[eid];cap=evidence['maximum_score'];caps[cap]+=1;reasons.update(evidence['reasons'])
            check_spans(cards[eid]['description'],evidence)
            assert len(payload['questions'])==1
            question=next(iter(payload['questions'].values()))
            assert len(question['criteria'])==cap+1
            assert payload['state']['request_semantics']==contract
            assert set(payload['state']['target_expert'])=={'expert_id','description'}
            measurement=budget.measure(**payload);assert budget.fits(**payload)
            max_reserved=max(max_reserved,*measurement.values())
            manifest[rid][eid]=dict(payload_sha256=digest(payload),maximum_score=cap,
                declared_evidence=evidence,context_budget=measurement)
            count+=1;outside+=old[rid]['scores'][eid]>cap
        if rid in example_ids: examples.append(dict(request_id=rid,contract=contract,calls=calls))
        if len(contracts)%200==0: print('prepared',len(contracts),'targets',count,flush=True)
    assert len(contracts)==1200 and count==16891 and dev==240
    # Strict original-development slice. This is historical diagnostic evidence,
    # not a calibration of new unobserved v4 scores or an independent test.
    with csvpath.open() as f: rows=list(csv.DictReader(f))
    devrows=[r for r in rows if r['partition']=='development'];assert len(devrows)==240
    baseline={}
    for arm in ['equal','role_t1','role_t2','fit_t1','fit_t2']:
        groups=collections.defaultdict(list)
        for r in devrows: groups[r['family']].append(int(r[arm+'_em']))
        assert len(groups)==20
        baseline[arm]=dict(macro_em=statistics.mean(statistics.mean(v) for v in groups.values()),
            correct=sum(int(r[arm+'_em']) for r in devrows),n=len(devrows))
    calibration=dict(status='blocked_on_new_v4_scores_and_real_paired_generations',
        original_development_requests=240,historical_dev_baseline=baseline,
        temperature_candidates=CONFIG['calibration']['temperature_candidates'],
        seeds=CONFIG['calibration']['seeds'],
        arms=['equal','softmax_t1.0','softmax_t2.0','probe_high','probe_low'],
        maximum_generation_jobs=240*5*3,probe_ties='skip high/low only when all new v4 scores tie',
        probe='From equal, transfer 0.25/k between highest and lowest v4 scored members in both directions.',
        required='Freeze new score decisions and generation/RNG/EM protocol, export jobs via build_jobs, run real generations, independently audit quality, then summarize_measurements.',
        no_per_expert_utility_identification=True,new_independent_confirmation_required=True)
    save(OUT/'contracts.json',contracts);save(OUT/'target_manifest.json',manifest);save(OUT/'examples.json',examples)
    save(OUT/'calibration_preparation.json',calibration)
    for name,sha in {**sources,**pins}.items(): assert file_sha(ROOT/name)==sha,name
    code=['scripts/jev_request_semantics_v4.py','scripts/jev_dpp_request_fit_v4.py',
          'scripts/jev_score_utility_calibration_v4.py','scripts/prepare_jev_request_fit_v4.py',
          'configs/jev_request_fit_score_v4.json','tests/test_jev_request_fit_v4.py']
    audit=dict(passed=True,status='offline_prepared_no_quality_claim',algorithm_version=VERSION,rubric_id=RUBRIC_ID,
        requests=len(contracts),targets=count,original_development_requests=dev,operation_coverage=dict(ops),
        required_subskills_nonempty=sum(bool(c['operation_graph']) for c in contracts.values()),
        maximum_score_counts=dict(caps),requests_all_members_capped_one=all_capped_one,
        cap_reasons=dict(reasons),maximum_proxy_reserved_tokens=max_reserved,
        historical_v3_scores_outside_proposed_v4_ceiling=outside,
        historical_comparison_warning='Different proposed rubric; not a count of proven v3 capability errors, not new scores or measured v4 quality.',
        api_calls=0,new_scores=0,generations=0,default_method_changed=False,
        calibration_status=calibration['status'],source_sha256=sources,historical_pins=pins,
        implementation_sha256={n:file_sha(ROOT/n) for n in code},
        output_sha256={n:file_sha(OUT/n) for n in ['contracts.json','target_manifest.json','examples.json','calibration_preparation.json']})
    save(OUT/'audit.json',audit)
    print(json.dumps({k:audit[k] for k in ['passed','requests','targets','maximum_score_counts','requests_all_members_capped_one','maximum_proxy_reserved_tokens','calibration_status']},indent=2))


if __name__=='__main__': main()
