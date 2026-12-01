"""Thin local SystemOne HTTP wrapper around the unmodified publisher runtime."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

import torch
from fastapi import FastAPI, HTTPException
import uvicorn

ROOT = Path('/checkpoint')
WORK = Path('/model')
MODEL = 'pplx-decider-flash-v1.2'
REVISION = '9ff7cf9838e59df461c276b7699d56b244d2af58'
LIMIT = 65536


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


manifest=json.loads((ROOT/'download_manifest.json').read_text())
assert manifest['complete'] and manifest['revision']==REVISION and not manifest['quantized']
for name,expected in manifest['native_file_sha256'].items():
    assert sha(ROOT/name)==expected,name
    target=WORK/name;target.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(ROOT/name,target)
for entry in manifest['weights']:
    target=WORK/entry['file'];size=0;h=hashlib.sha256()
    with gzip.open(ROOT/entry['stored'],'rb') as source,target.open('wb') as dest:
        for block in iter(lambda:source.read(8<<20),b''):
            dest.write(block);h.update(block);size+=len(block)
    assert h.hexdigest()==entry['sha256'] and size==entry['raw_bytes'],entry['file']
    print('RESTORED_EXACT_BF16',entry['file'],size,flush=True)

sys.path.insert(0,str(WORK/'source/src'))
from pplx_decider import Decider, RequestError, LengthError

decider=Decider.from_pretrained(WORK,device='cuda',fast=False,max_length=LIMIT,cpu_threads=8)
assert abs(decider.temperature-1.5539092221462472)<1e-12
app=FastAPI()
lock=threading.Lock()
counter={'completed':0,'errors':0,'active':0}


@app.get('/health')
def health():
    return {'ready':True,'model':MODEL,'revision':REVISION}


@app.get('/v1/models')
def models():
    return {'models':[dict(name=MODEL,repo=manifest['repo'],revision=REVISION,
        device='cuda',dtype='bfloat16',temperature=decider.temperature,
        max_length=LIMIT,max_options=255,truncate=False,fast=False,
        attention_mode='noncausal_full_attention',weights='native BF16 restored losslessly',
        torch=torch.__version__,transformers=__import__('transformers').__version__,
        model_manifest_sha256=sha(ROOT/'download_manifest.json'),
        requests=dict(counter))]}


@app.post('/v1/systemone')
def systemone(payload:dict):
    if payload.get('model',MODEL)!=MODEL:
        raise HTTPException(400,'Requested model does not match pinned local model')
    if payload.get('images'):
        raise HTTPException(400,'This deployment is configured for text Choice routing')
    request={k:payload[k] for k in ['state','questions'] if k in payload}
    try:
        plans=decider.encoder.plan(request,LIMIT)
        # The project uses one question containing all193 options: never split options.
        if len(request.get('questions',{}))==1 and len(plans)!=1:
            raise ValueError('One whole-pool question must remain one sequence')
        with lock:
            counter['active']=1;begun=time.monotonic()
            try:
                response=decider.decide(request)
                torch.cuda.synchronize()
                counter['completed']+=1
            finally:
                counter['active']=0
        return dict(response,model=MODEL,truncated=False,model_revision=REVISION,
                    inference_seconds=time.monotonic()-begun)
    except (RequestError,LengthError,ValueError) as error:
        counter['errors']+=1
        raise HTTPException(422,str(error)) from None
    except torch.cuda.OutOfMemoryError:
        counter['errors']+=1
        torch.cuda.empty_cache()
        raise HTTPException(503,'CUDA capacity exceeded; request was not truncated') from None


if __name__=='__main__':
    uvicorn.run(app,host='127.0.0.1',port=int(os.environ.get('PPLX_PORT','8009')))
