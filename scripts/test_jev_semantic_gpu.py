"""Real assets: generation plus numerical composition checks on an idle GPU."""
import argparse
import json
from pathlib import Path
import time
import torch
from jev_semantic_router import load_pool,atomic,digest,file_sha
from jev_semantic_composition import activate_decision
from logo193_bf16_runtime import Runtime193

ROOT=Path('/workspace')


def check_packing(runtime,indices,weights):
    runtime.activate(indices,weights,fusion=False);runtime.check_activation(indices,weights)
    torch.manual_seed(23);max_error=0.
    for key,layer in runtime.layers.items():
        a=runtime.pool.arrays[key+'.lora_A.weight'][indices].float().cuda()
        b=runtime.pool.arrays[key+'.lora_B.weight'][indices].float().cuda()
        w=torch.tensor(weights,device='cuda',dtype=torch.float32)
        # Probe complete update, including all original A/B branches; no base term.
        x=torch.randn(a.shape[-1],device='cuda',dtype=torch.float32)*.01
        expected=torch.bmm(b,torch.matmul(a,x).unsqueeze(-1)).squeeze(-1)
        expected=(expected*w[:,None]).sum(0)
        actual=layer.B.float()@(layer.A.float()@x)
        error=(actual-expected).norm()/expected.norm().clamp_min(1e-10)
        if not torch.isfinite(error) or error>.025:raise AssertionError(f'Packed update mismatch: {key} {error.item()}')
        max_error=max(max_error,error.item())
        del a,b,x,expected,actual
    return dict(k=len(indices),relative_l2_error_max=max_error,checked_layers=len(runtime.layers),tolerance=.025)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--routing-root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--packing-only',action='store_true');args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    _,meta=load_pool(ROOT)
    runtime=Runtime193()
    # Jev generation has no use for hidden-state collection or LoGo scoring.
    runtime.hook.remove();runtime.hidden=None
    del runtime.score_A,runtime.score_B
    checks=[]
    for k in [1,5,193]:
        ids=list(range(k));z=sum(range(1,k+1));weights=[(i+1)/z for i in ids]
        checks.append(check_packing(runtime,ids,weights))
    runtime.activate([]);runtime.check_activation([],[])
    precheck=dict(passed=True,packing=checks,base_isolation=True,memory=runtime.memory())
    atomic(out/'gpu_prechecks.json',precheck)
    if args.packing_only:return
    run=args.routing_root;protocol=json.loads((run/'protocol.json').read_text())
    for rel,h in protocol['source_sha256'].items():assert file_sha(ROOT/rel)==h
    reqs=json.loads((run/'requests.json').read_text());assert digest(reqs)==protocol['requests_sha256']
    # Read no reference answers here. Quality assessment is a separate process.
    for item in reqs:
        rid=item['request_id'];p=run/'decisions'/(rid+'.json')
        if not p.exists():raise ValueError('Routing is not complete for '+rid)
        decision=json.loads(p.read_text());assert decision['request']==item['request']
        assert decision['protocol_sha256']==digest(protocol)
        ids,weights=activate_decision(runtime,decision,meta)
        original=runtime.tokenizer(item['request'],add_special_tokens=True).input_ids
        if len(original)>2048:raise ValueError('Smoke request exceeds input limit; not truncated')
        inputs=torch.tensor([original],device='cuda');rows=[]
        choice_first=meta['local_indices'][decision['order'][0]] if decision['order'] else None
        variants=[('base',[],[]),('jev_score',ids,weights),('jev_equal',ids,[1/len(ids)]*len(ids) if ids else []),
                  ('choice_top1',[choice_first],[1.]) if choice_first is not None else ('choice_top1',[],[])]
        for name,indices,coefficients in variants:
            runtime.activate(indices,coefficients,fusion=False);runtime.check_activation(indices,coefficients)
            start=time.monotonic()
            with torch.inference_mode():
                tokens=runtime.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),max_new_tokens=256,
                    do_sample=False,use_cache=True,pad_token_id=runtime.tokenizer.pad_token_id)[0,len(original):].cpu().tolist()
            rows.append(dict(variant=name,local_indices=indices,weights=coefficients,tokens=tokens,
                decoded=runtime.tokenizer.decode(tokens,skip_special_tokens=True),seconds=time.monotonic()-start,
                input_tokens=len(original),input_ids_sha256=digest(original)))
            print('GENERATED',rid,name,len(tokens),flush=True)
        atomic(out/(rid+'.json'),dict(request=item,decision_sha256=file_sha(p),generations=rows))
    atomic(out/'status.json',dict(status='complete',requests=len(reqs),generations=4*len(reqs),memory=runtime.memory(),
        generation='BF16, greedy, full sum of BA, input<=2048 without truncation, output<=256',
        source_sha256={n:file_sha(ROOT/'scripts'/n) for n in ['jev_semantic_composition.py','test_jev_semantic_gpu.py','logo193_bf16_runtime.py','logo_bf16_runtime.py']}))

if __name__=='__main__':main()
