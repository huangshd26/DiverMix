"""Run whole-pool Jev on unlabeled CodeXGLUE contexts; keep API credentials in memory."""
import concurrent.futures
import getpass
import sys
from pathlib import Path
import time

from codexglue_table2 import OUT, CHOICE, ROOT, KERNEL, TASKS, key, source, jsonl, read, atomic, sha
from jev_frozen_full20_choice import EXPECTED_MODEL, Backend
from jev_specific_choice import ask_choice
from jev_semantic_backend import ContextBudget
from jev_semantic_router import digest
from run_jev_frozen_full20_v3 import choose_and_weight
import numpy as np


def main():
    from typesafe_sdk import RetryPolicy, TypeSafeClient
    import fcntl
    lock=(OUT/'choice.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ph=sha(OUT/'protocol.json')
    cards=read(CHOICE/'choice_cards.json')
    q=read(CHOICE/'question.json')
    registry=read(KERNEL/'adapter_registry.json')
    ids=[row['expert_id'] for row in registry]
    kernel=np.load(KERNEL/'parameter_kernel.npy')
    inputs={key(r['context']):r['context'] for task in TASKS for r in jsonl(source(task))}
    assert len(inputs)==33700
    budget=ContextBudget(ROOT/'models/Llama-3.1-8B/tokenizer.json')
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(ROOT/'models/Llama-3.1-8B/tokenizer.json'))
    longest=max(inputs,key=lambda k:len(tok.encode(inputs[k]).ids))
    assert budget.fits({'request':inputs[longest]},q)
    secret=getpass.getpass('OpenRouter credential: ').strip()
    assert secret
    def work(k):
        dest=OUT/'routes'/(k+'.json')
        if dest.exists():
            row=read(dest)
            assert row['protocol_sha256']==ph and row['actual_model']==EXPECTED_MODEL and row['choice_key']==k
            return
        with TypeSafeClient(api_key=secret,base_url='https://openrouter.ai/api',model='typesafe/jev-1.14',
                            timeout=90,retry=RetryPolicy(max_retries=0)) as client:
            backend=Backend(client,OUT/'choice_cache'/k,digest(dict(protocol=ph,choice_key=k)),
                            ContextBudget(ROOT/'models/Llama-3.1-8B/tokenizer.json'),secret)
            backend.actual_model=EXPECTED_MODEL
            result=ask_choice(backend,inputs[k],cards)
            assert backend.actual_model==EXPECTED_MODEL and len(backend.references)==1
            mix=choose_and_weight(result['probabilities'],kernel,ids)
            atomic(dest,dict(choice_key=k,protocol_sha256=ph,actual_model=backend.actual_model,
                             indices=mix['indices'],weights=mix['weights'],choice=result,reference=backend.references[0]))
    try:
        work(longest)
        atomic(OUT/'choice_preflight.json',dict(passed=True,choice_key=longest,actual_model=EXPECTED_MODEL))
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            keys=list(inputs)
            for i in range(0,len(keys),8):
                list(pool.map(work,keys[i:i+8]))
                atomic(OUT/'choice_status.json',dict(completed=min(i+8,len(keys)),expected=len(keys),updated=time.time()))
        atomic(OUT/'choice_complete.json',dict(count=len(inputs),protocol_sha256=ph))
    except Exception as error:
        message=str(error).replace(secret,'[REDACTED]')
        atomic(OUT/'choice_error.json',dict(error=message[:1600],time=time.time()))
        raise SystemExit(message[:1000]) from None

if __name__=='__main__':
    main()
