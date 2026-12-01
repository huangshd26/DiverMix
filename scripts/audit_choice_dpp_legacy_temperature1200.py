"""Independent legacy raw-Score provenance and temperature-softmax audit."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORE = ROOT/'reports/choice_dpp_b095_score1200_gpu1_crn'
B095 = ROOT/'reports/choice_dpp_b095_equal1200_crn'
FIT = ROOT/'reports/choice_dpp_b095_fit_score1200_gpu0_crn'
UNITNORM = ROOT/'reports/choice_dpp_b095_equal_unitnorm1200_crn'
EQUAL = ROOT/'reports/choice_dpp_r16_equal1200'
NORM = ROOT/'reports/choice_dpp_r16_prob1200'
SOURCE = ROOT/'reports/jev_choice_mixture1200'
LEGACY_T1 = ROOT/'reports/choice_dpp_b095_score_softmax1200_crn'
LEGACY_T1_METHOD = 'jev_choice_dpp_r16_e1_b095_legacy_score_softmax_crn'
FIT_SOFT = ROOT/'reports/choice_dpp_b095_fit_score_softmax1200_crn'
FIT_SOFT_METHOD = 'jev_choice_dpp_r16_e1_b095_fit_score_softmax_crn'
ARMS = {'t15': (1.5, 'choice_dpp_b095_legacy_score_t15_1200_crn', 'jev_choice_dpp_r16_e1_b095_legacy_score_t15_crn'),
        't20': (2.0, 'choice_dpp_b095_legacy_score_t20_1200_crn', 'jev_choice_dpp_r16_e1_b095_legacy_score_t20_crn')}
ARM = None
OUT = None
METHOD = None

SCORE_METHOD = 'jev_choice_dpp_r16_e1_b095_score_crn'
B095_METHOD = 'jev_choice_dpp_r16_e1_b095_equal_crn'
FIT_METHOD = 'jev_choice_dpp_r16_e1_b095_fit_score_crn'
UNITNORM_METHOD = 'jev_choice_dpp_r16_e1_b095_equal_unitnorm_crn'
EQUAL_METHOD = 'jev_choice_dpp_r16_e1_equal'
NORM_METHOD = 'jev_choice_dpp_r16_e1_prob'


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):
    with path.open() as stream: return [json.loads(line) for line in stream if line.strip()]
def digest(value): return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()).hexdigest()
def configure(arm):
    global ARM,OUT,METHOD
    ARM=arm
    _,name,METHOD=ARMS[arm]
    OUT=ROOT/'reports'/name


def location(method):
    return {METHOD:OUT,SCORE_METHOD:SCORE,B095_METHOD:B095,FIT_METHOD:FIT,
            UNITNORM_METHOD:UNITNORM,LEGACY_T1_METHOD:LEGACY_T1,FIT_SOFT_METHOD:FIT_SOFT,EQUAL_METHOD:EQUAL,NORM_METHOD:NORM}.get(method,SOURCE)


def audit(final=False):
    p=read(OUT/'protocol.json');oldp=read(SCORE/'protocol.json')
    assert (p['rho'],p['eta'],p['beta'])==(16.,1.,.95)
    assert p['physical_gpu'] in [0,1,2] and p['uniform_blending'] is False and p['parameter_norm_scaling'] is False
    t=p['weight_temperature'];assert t==ARMS[ARM][0] and p['temperature_arm']==ARM
    assert p['score_source']=='reports/choice_dpp_b095_score1200_gpu1_crn'
    for name,h in p['source_sha256'].items():assert sha(ROOT/name)==h,name
    for name,h in p['files'].items():assert sha(OUT/name)==h,name
    for name,h in read(OUT/'previous_manifest.json')['files'].items():assert sha(ROOT/name)==h,name
    assert sha(SCORE/'protocol.json')==p['score_source_protocol_sha256']
    assert oldp['score_source_protocol_sha256']==p['original_score_namespace_sha256']
    from jev_semantic_router import RUBRIC_EN,COMMON_RULES_EN,SCORE_EN
    assert p['score_criteria']==oldp['score_criteria']==RUBRIC_EN
    mix=read(OUT/'mixtures.json');legacy=read(SCORE/'mixtures.json');equal=read(B095/'mixtures.json')
    requests=read(OUT/'requests.json');cards=read(SCORE/'cards.json');env=read(SCORE/'api_environment.json')
    models=set();batch_count=question_count=0;max_error=0.
    for req in requests:
        rid=req['request_id'];m=mix[rid];old=legacy[rid];selected=m['expert_ids']
        dpath=SCORE/'decisions'/(rid+'.json');d=read(dpath)
        assert sha(dpath)==old['decision_sha256']==m['source_score_decision_sha256']
        assert d['protocol_sha256']==p['original_score_namespace_sha256']
        assert m['indices']==old['indices']==equal[rid]['indices']
        assert m['k']==len(selected)==old['k'] and selected==old['expert_ids']==d['selected_expert_ids']
        namespace=digest(dict(protocol_sha256=p['original_score_namespace_sha256'],request_id=rid,environment=env))
        scores={}
        for path in (SCORE/'routing'/rid/'calls').glob('*.json'):
            if '.attempt-' in path.name or path.name=='actual_model.json':continue
            r=read(path);payload=r['payload'];q=payload['questions'];raw=r['response']
            assert r['namespace']==namespace and r['phase']=='score'
            assert path.stem==digest(dict(namespace=namespace,payload=payload))
            assert payload['state']==dict(request=req['request'],selected_experts=[cards[e] for e in selected])
            assert set(q)==set(raw['answers']) and 1<=len(q)<=16
            models.add(raw['model']);assert raw['model']==d['actual_model']
            for name,question in q.items():
                eid=name.removeprefix('responsibility_');assert eid in selected and eid not in scores
                assert question==dict(type='score',criteria=RUBRIC_EN,instructions=COMMON_RULES_EN+f'The target expert is {eid}; its card is in selected_experts. '+SCORE_EN)
                value=raw['answers'][name]['score']
                assert not isinstance(value,bool) and math.isfinite(value) and 0<=value<=4
                scores[eid]=value;question_count+=1
            batch_count+=1
        assert set(scores)==set(selected) and scores==m['scores']==old['scores']==d['scores']
        raw_values=np.array([scores[e] for e in selected],dtype=np.float64)
        # Independent log-sum-exp normalization (not the production helper).
        z=raw_values/t;expected=np.exp(z-np.logaddexp.reduce(z))
        actual=np.array(m['weights'],dtype=np.float64)
        assert np.allclose(actual,expected,atol=1e-14,rtol=1e-12)
        max_error=max(max_error,float(np.max(abs(actual-expected))))
        assert math.isclose(math.fsum(m['weights']),1.,abs_tol=1e-12)
        total=math.fsum(scores.values())
        linear=[scores[e]/total if total else 1/len(selected) for e in selected]
        assert old['weights']==linear==[d['weights'][e] for e in selected]
        assert m['nonzero_weight_k']==sum(w>0 for w in m['weights'])
        assert m['weight_temperature']==t and m['weight_fallback_reason'] is None
    assert len(mix)==len(requests)==1200 and question_count==16891 and batch_count==1648
    assert models==set(read(SCORE/'routing_audit.json')['actual_models'])
    reference=read(OUT/'reference_rng.json');mapping=read(OUT/'mapping.json');cumulative=0;refs=0
    for task in p['datasets']:
        for i,row in enumerate(rows(EQUAL/EQUAL_METHOD/task/'records.jsonl')):
            rid=mapping[task][i];ref=reference['requests'][rid]
            assert ref['task']==task and ref['index']==i and ref['seed']==0 and ref['start_offset']==4*cumulative
            assert ref['reference_generated_tokens']==row['generated_tokens']==len(row['output_tokens'])
            cumulative+=row['generated_tokens'];refs+=1
        assert reference['boundary_offsets'][task]==4*cumulative
    assert refs==1200
    result=dict(passed=True,final=final,requests=1200,weight_temperature=t,legacy_raw_batches_verified=batch_count,
        legacy_raw_questions_verified=question_count,old_raw_scores_and_selected_members_unchanged=1200,
        actual_models=sorted(models),independent_softmax_max_error=max_error,api_calls=0,
        original_sources_unchanged=True,protocol_sha256=sha(OUT/'protocol.json'),auditor_sha256=sha(Path(__file__)))
    if final:
        import torch
        from transformers import AutoTokenizer
        from jev_replaced20_scoring import score
        summary=read(OUT/'summary.json');assert summary['complete'] and read(OUT/'completion_audit.json')['passed']
        tok=AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True)
        count=offsets=0;recomputed={}
        for method in p['comparison_methods']:
            directory=location(method);ph=sha(directory/'protocol.json');families=collections.defaultdict(list);previous=None
            active=list(range(193)) if method.startswith('logo_') else []
            for task in p['datasets']:
                path=directory/method/task;meta=read(path/'complete.json');gold=rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl');records=rows(path/'records.jsonl')
                assert len(records)==len(gold)==50 and meta['protocol_sha256']==ph
                assert meta['records_sha256']==sha(path/'records.jsonl') and meta['end_state_sha256']==sha(path/'end_state.pt')
                assert meta['predecessor_end_state_sha256']==previous;previous=meta['end_state_sha256'];values=[]
                for i,(r,g) in enumerate(zip(records,gold)):
                    rid=mapping[task][i];assert r['index']==i and r['probe_active' if method.startswith('logo_') else 'previous_active']==active
                    decoded=tok.decode(r['output_tokens'],skip_special_tokens=True).strip();v=score(decoded,g['completion'],task)
                    assert r['prediction']==v['scored_text'] and r['score']==v['primary']
                    ids=np.asarray(tok.encode(g['context'],truncation=True,max_length=2048),dtype=np.int64)
                    assert len(ids)==r['input_tokens'] and hashlib.sha256(ids.tobytes()).hexdigest()==r['input_ids_sha256']
                    assert len(r['output_tokens'])==r['generated_tokens']<=256
                    if method==METHOD:
                        assert r['indices']==mix[rid]['indices'] and r['weights']==mix[rid]['weights']
                        ref=reference['requests'][rid];assert r['rng_seed']==0 and r['rng_start_offset']==ref['start_offset']
                        assert r['rng_end_offset']==ref['start_offset']+4*r['generated_tokens']
                        assert r['rng_reference_method']==EQUAL_METHOD;offsets+=1
                    active=r['indices'];values.append(float(v['primary']));count+=1
                assert abs(sum(values)/50-meta['average'])<1e-12;families[p['families'][task]].append(sum(values)/50)
                state=torch.load(path/'end_state.pt',map_location='cpu',weights_only=True)
                assert state['method']==method and state['active']==active and state['protocol_sha256']==ph
                if method==METHOD:
                    assert struct.unpack('<QQ',bytes(state['cuda_rng'].tolist()))==(0,records[-1]['rng_end_offset'])
                    assert state['cpu_rng'].tolist()==reference['cpu_rng_state']
            f={name:sum(v)/len(v) for name,v in families.items()};assert len(f)==20
            values=dict(macro=sum(f.values())/20,same_source=sum(v for n,v in f.items() if not n.startswith('bbh.'))/12,bbh=sum(v for n,v in f.items() if n.startswith('bbh.'))/8)
            for key,v in values.items():assert abs(v-summary['totals'][method][key])<1e-12
            recomputed[method]=values
        assert count==16800 and offsets==1200
        result.update(records_independently_redecoded_rescored=count,rng_start_offsets_verified=offsets,recomputed_macro20_source12_bbh8=recomputed)
    target=OUT/('independent_completion_audit.json' if final else 'independent_preflight_audit.json')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');ap.add_argument('--arm',choices=['t15','t20'],required=True);args=ap.parse_args();configure(args.arm);audit(args.final)
