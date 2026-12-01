"""Independent local-objective, frozen-artifact, and completed-score audit."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EQUAL=ROOT/'reports/choice_dpp_r16_equal1200'
EQUAL_METHOD='jev_choice_dpp_r16_e1_equal'
OUT=ROOT/'reports/choice_dpp_r16_prob1200'
SOURCE=ROOT/'reports/jev_choice_mixture1200'
PARAM=ROOT/'reports/parameter_dpp_v1'
METHOD='jev_choice_dpp_r16_e1_prob'


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def rows(p):
    with Path(p).open() as f:return [json.loads(line) for line in f if line.strip()]
def objective(L,S):
    if not S:return 0.
    sign,value=np.linalg.slogdet(L[np.ix_(S,S)])
    return float(value) if sign>0 else -math.inf


def audit(final=False):
    p=read(OUT/'protocol.json');assert p['rho']==16 and p['eta']==1
    for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h,n
    for n,h in p['files'].items():assert sha(OUT/n)==h,n
    for n,h in read(OUT/'baseline_manifest.json')['files'].items():assert sha(SOURCE/n)==h,n
    for n,h in read(OUT/'equal_manifest.json')['files'].items():assert sha(EQUAL/n)==h,n
    assert (OUT/'requests.json').read_bytes()==(SOURCE/'requests.json').read_bytes()
    assert (OUT/'mapping.json').read_bytes()==(SOURCE/'mapping.json').read_bytes()
    K=np.load(PARAM/'parameter_kernel.npy');registry=read(PARAM/'adapter_registry.json')
    choices=read(OUT/'choices.json');mixtures=read(OUT/'mixtures.json');mapping=read(OUT/'mapping.json')
    equal_mixtures=read(EQUAL/'mixtures.json')
    checks=0;max_remaining=-math.inf
    for rid,r in mixtures.items():
        c=r['candidates'];probs=np.array([choices[rid][registry[i]['expert_id']] for i in c])
        assert set(c)=={i for i,e in enumerate(registry) if choices[rid][e['expert_id']]>0}
        q=np.sqrt(16*probs/probs.max());L=q[:,None]*K[np.ix_(c,c)]*q[None,:]
        S=r['refined']['selected'];value=objective(L,S)
        assert abs(value-r['logdet'])<1e-8 and value>=r['greedy']['logdet']-1e-8
        assert sorted(c[i] for i in S)==r['indices']==equal_mixtures[rid]['indices']
        selected_probs=[choices[rid][registry[i]['expert_id']] for i in r['indices']]
        mass=math.fsum(selected_probs)
        assert r['selected_choice_mass']==mass
        assert r['weights']==[v/mass for v in selected_probs]
        assert abs(sum(r['weights'])-1)<1e-10
        outside=[i for i in range(len(c)) if i not in S]
        neighbors=[S+[i] for i in outside]+[[i for i in S if i!=removed] for removed in S]
        neighbors += [[i for i in S if i!=removed]+[added] for removed in S for added in outside]
        for candidate in neighbors:
            gain=objective(L,candidate)-value;assert gain<1e-8
            max_remaining=max(max_remaining,gain);checks+=1
    result=dict(passed=True,requests=len(mixtures),rho=16,eta=1,selection_weights_conditional_original_choice=True,identical_equal_subsets=1200,
                independent_neighbor_checks=checks,maximum_remaining_gain=max_remaining,
                all_original_baseline_and_choice_hashes_unchanged=True,final=final,api_calls=0,
                auditor_sha256=sha(Path(__file__)),protocol_sha256=sha(OUT/'protocol.json'))
    if final:
        from jev_replaced20_scoring import score
        s=read(OUT/'summary.json');assert s['complete'] and read(OUT/'completion_audit.json')['passed']
        scored=0;recomputed={}
        for method in p['comparison_methods']:
            root=OUT if method==METHOD else EQUAL if method==EQUAL_METHOD else SOURCE;families=collections.defaultdict(list)
            for task in p['datasets']:
                data=rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl');records=rows(root/method/task/'records.jsonl')
                assert len(data)==len(records)==50
                values=[]
                for r,gold in zip(records,data):
                    value=float(score(r['prediction'],gold['completion'],task)['primary'])
                    assert value==r['score'];values.append(value);scored+=1
                families[p['families'][task]].append(sum(values)/50)
            fam={f:sum(v)/len(v) for f,v in families.items()}
            totals=dict(macro=sum(fam.values())/20,same_source=sum(v for f,v in fam.items() if not f.startswith('bbh.'))/12,
                        bbh=sum(v for f,v in fam.items() if f.startswith('bbh.'))/8)
            for name,value in totals.items():assert abs(value-s['totals'][method][name])<1e-12
            recomputed[method]=totals
        assert scored==8400
        result.update(records_independently_rescored=scored,macro20_source12_bbh8_recomputed=recomputed)
    path=OUT/('independent_completion_audit.json' if final else 'independent_preflight_audit.json')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');a=ap.parse_args();audit(a.final)
