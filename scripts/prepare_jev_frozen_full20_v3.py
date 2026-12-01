"""Prepare the frozen Jev method on the exact full-v3 baseline inputs, offline."""
import collections
import hashlib
import json
from pathlib import Path
import statistics
from jev_semantic_router import atomic as save, file_sha as sha, digest
from verify_jev_final_method import validate as validate_method

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/jev_frozen_kernel075_full20_v3'
DATA=ROOT/'data/jev_benchmarks/replaced20_v3'
OLD=ROOT/'reports/logo193_amazon2k20_bf16'
NEW=ROOT/'reports/logo193_new4_dbpedia2k_gpu2'
CHOICE=ROOT/'reports/jev_choice_replaced20_v2_openrouter1200'
METHOD='jev_frozen_choice_dpp_kernel075'
BASELINES=['base','loraretriever','logo_norm','logo_entropy']
PROFILE='configs/jev_choice_dpp_kernel_tw075_v1.json'

def read(p):return json.loads(p.read_text())
def rows(p):
 with p.open() as f:return [json.loads(line) for line in f if line.strip()]
def source(task):return NEW if task in read(NEW/'protocol.json')['datasets'] else OLD
def text_key(text):return hashlib.sha256(text.encode()).hexdigest()
def stop():
 if (OUT/'stop_requested.json').exists():raise RuntimeError('Own experiment stop requested')

def prepare():
 stop();OUT.mkdir(exist_ok=True);validate_method()
 if (OUT/'preparation.json').exists():
  p=read(OUT/'preparation.json')
  for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h,n
  for n,h in p['output_sha256'].items():assert sha(OUT/n)==h,n
  return p
 p=read(DATA/'full20/protocol.json');manifest=read(DATA/'manifest.json')
 assert read(ROOT/'reports/jev_replaced20_v3_data_audit/audit.json')['passed']
 assert read(ROOT/'reports/logo193_current20_v3_overview/overview_audit.json')['passed']
 assert len(p['datasets'])==24 and p['total_per_method']==55046
 baseline_manifest={};deps={PROFILE:sha(ROOT/PROFILE)};sources={}
 for r in [OLD,NEW]:
  q=read(r/'protocol.json');assert read(r/'completion_audit.json')['passed']
  assert q['generation']==p['generation'] and q['experts']==193
  for name in ['protocol.json',('summary.json' if (r/'summary.json').exists() else 'comparison/summary.json'),'completion_audit.json']:
   baseline_manifest[str((r/name).relative_to(ROOT))]=sha(r/name)
 for name in ['manifest.json','full20/protocol.json','full20/requests.jsonl','full20/mapping.json','tasks.json']:
  deps[str((DATA/name).relative_to(ROOT))]=sha(DATA/name)
 mapping=read(DATA/'full20/mapping.json');requests=rows(DATA/'full20/requests.jsonl')
 byid={r['request_id']:r for r in requests};assert len(byid)==55046
 for t in p['datasets']:
  r=source(t);q=read(r/'protocol.json');f=DATA/'full20/inputs'/Path(*t.split('.',1))/'test.jsonl'
  assert sha(f)==p['data_sha256'][t]==q['data_sha256'][t]
  assert manifest['files'][str(f.relative_to(DATA))]==sha(f)
  rr=rows(f);assert len(rr)==len(mapping[t])==p['samples'][t]
  assert all(byid[rid]['request']==x['context'] for rid,x in zip(mapping[t],rr))
  deps[str(f.relative_to(ROOT))]=sha(f);sources[t]=str(r.relative_to(ROOT))
  for method in BASELINES:
   loc=r/method/t;meta=read(loc/'complete.json')
   assert meta['samples']==len(rr) and meta['input_sha256']==sha(f)
   assert meta['protocol_sha256']==sha(r/'protocol.json')
   assert meta['records_sha256']==sha(loc/'records.jsonl') and meta['end_state_sha256']==sha(loc/'end_state.pt')
   for n in ['complete.json','records.jsonl','end_state.pt']:
    baseline_manifest[str((loc/n).relative_to(ROOT))]=sha(loc/n)
 assert read(CHOICE/'independent_audit.json')['passed']
 oldreq=read(CHOICE/'requests.json');imported={}
 for req in oldreq:
  rid=req['request_id'];f=CHOICE/'requests'/rid/'choice.json';d=read(f)
  assert d['request_sha256']==digest(req['request']) and len(d['probabilities'])==193
  call=CHOICE/'requests'/rid/'calls'/(d['call_signature']+'.json')
  raw=read(call);assert raw['payload']==dict(state={'request':req['request']},questions=read(CHOICE/'question.json'))
  imported[text_key(req['request'])]=dict(old_request_id=rid,choice_file=str(f.relative_to(ROOT)),call_file=str(call.relative_to(ROOT)))
  for path in [f,call]:deps[str(path.relative_to(ROOT))]=sha(path)
 for n in ['protocol.json','question.json','choice_cards.json','requests.json','summary.json','independent_audit.json']:
  deps[str((CHOICE/n).relative_to(ROOT))]=sha(CHOICE/n)
 unique={text_key(r['request']):r['request'] for r in requests}
 assert len(unique)==55020 and len(set(unique)&set(imported))==1200
 save(OUT/'mapping.json',mapping);save(OUT/'baseline_sources.json',sources)
 save(OUT/'imported_choice_index.json',imported);save(OUT/'baseline_manifest.json',dict(files=baseline_manifest))
 (OUT/'requests.jsonl').write_bytes((DATA/'full20/requests.jsonl').read_bytes())
 for n in ['question.json','choice_cards.json']:(OUT/n).write_bytes((CHOICE/n).read_bytes())
 with (OUT/'unique_choice_inputs.jsonl').open('w') as f:
  for key,text in unique.items():f.write(json.dumps(dict(choice_key=key,request=text),ensure_ascii=False)+'\n')
 # Base reference offsets follow each original complete stream, including the
 # replaced tasks that precede retained rows. No gold values enter this plan.
 refs={};boundaries={}
 for r in [OLD,NEW]:
  cumulative=0;q=read(r/'protocol.json')
  for t in q['datasets']:
   rr=rows(r/'base'/t/'records.jsonl')
   for i,x in enumerate(rr):
    n=x['generated_tokens'];assert n==len(x['output_tokens']) and 0<n<=256
    if t in p['datasets'] and source(t)==r:
     refs[mapping[t][i]]=dict(task=t,index=i,seed=0,start_offset=4*cumulative,reference_generated_tokens=n,reference_root=str(r.relative_to(ROOT)))
    cumulative+=n
   boundaries[str(r.relative_to(ROOT))+':'+t]=4*cumulative
 assert len(refs)==55046
 save(OUT/'reference_rng.json',dict(method='base',requests=refs,source_boundaries=boundaries,
  policy='Exact per-request Base RNG from the two original streams; other three baseline RNG streams differ'))
 examples=sorted([r for r in requests if text_key(r['request']) not in imported],key=lambda r:len(r['request']),reverse=True)[:3]
 save(OUT/'api_input_examples.json',[dict(request_id=r['request_id'],payload=dict(state={'request':r['request']},questions=read(OUT/'question.json'))) for r in examples])
 outputs=['mapping.json','baseline_sources.json','imported_choice_index.json','baseline_manifest.json','requests.jsonl',
          'question.json','choice_cards.json','unique_choice_inputs.jsonl','reference_rng.json','api_input_examples.json']
 result=dict(passed=True,requests=55046,unique_request_texts=55020,families=20,units=24,
  existing_choice_unique=1200,existing_choice_request_exposures=sum(text_key(r['request']) in imported for r in requests),
  new_unique_choice_calls=53820,score_calls=0,baseline_records_reused=220184,baselines=BASELINES,
  data_version='jev-replaced20-v3',generation=p['generation'],method_version=read(ROOT/PROFILE)['version'],
  baseline_scope='Audited old16 + new4 source runs; no new baseline generation',
  source_sha256=deps,output_sha256={n:sha(OUT/n) for n in outputs},
  historical_choice_mean_input_tokens=read(CHOICE/'summary.json')['cost']['input_tokens']/1200,
  historical_choice_mean_output_tokens=read(CHOICE/'summary.json')['cost']['output_tokens']/1200)
 save(OUT/'preparation.json',result)
 (OUT/'preparation.md').write_text('# Jev冻结方案全量v3准备\n\n55046请求/20家族/193池，四基线220184条逐记录来源已固定。\n'
  '复用1200个独特请求Choice（覆盖1203条），相同请求正文共享同一Choice缓存，共需53820次新Choice成功调用。\n'
  'API仅原请求及冻结193专家公开描述；不发送标签、task ID、基线输出、RNG或参考答案。样例见api_input_examples.json。\n'
  '算法rho16/eta1/beta.95/T_w.75、原生幅度/原EM固定。原四基线为跨轮结果，逐请求对齐Base采样起点；不声称四基线全部共同随机数或统一20任务原始流。\n'
  '新Choice外发/费用授权及凭证尚待落实；目前0新API/0生成，不报告新EM。\n')
 print(json.dumps({k:v for k,v in result.items() if not k.endswith('sha256')},ensure_ascii=False))
 return result

if __name__=='__main__':prepare()
