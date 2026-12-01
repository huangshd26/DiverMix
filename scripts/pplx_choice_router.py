"""Pinned Perplexity native Choice -> original DPP/Kernel, with its own cache."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time
import urllib.parse
import urllib.request
import uuid

from kev_local_backend import atomic, digest, ordered_digest, file_sha
from jev_semantic_router import validate_response, choice_question

ROOT=Path(__file__).resolve().parents[1]
VERSION='pplx-flash-native-choice-dpp-kernel075-v1'


class NativeBudget:
    def __init__(self,root,config):
        import sys
        from transformers import AutoProcessor
        checkpoint=Path(root)/config['checkpoint']
        sys.path.insert(0,str(checkpoint/'source/src'))
        from pplx_decider.protocol import Encoder
        codes=json.loads((checkpoint/'decision_config.json').read_text())['codes']
        self.encoder=Encoder(AutoProcessor.from_pretrained(checkpoint,local_files_only=True),codes)
        self.limit=config['expected_model_info']['max_length']

    def measure(self,state,questions):
        chunks=self.encoder.plan(dict(state=state,questions=questions),self.limit)
        if len(chunks)!=1:
            raise ValueError('Whole-pool Choice may not be split')
        return dict(input_tokens=chunks[0].length,sequences=1,truncated=False)


class Backend:
    def __init__(self,root=ROOT,config=None,*,replay_only=False,probe=None,client=None,budget=None):
        self.root=Path(root)
        self.config=config or json.loads((self.root/'configs/pplx_local_choice_v1.json').read_text())
        c=self.config
        u=urllib.parse.urlsplit(c['base_url'])
        if u.scheme!='http' or u.hostname not in ['127.0.0.1','localhost','::1']:
            raise ValueError('Only the local pinned deployment is allowed')
        for n,h in c['artifact_sha256'].items():
            if file_sha(self.root/n)!=h:
                raise ValueError('Changed native artifact: '+n)
        self.identity=digest({k:c[k] for k in ['version','provider','expected_model_info','artifact_sha256','base_url','model']})
        self.base=(self.root/c['cache_root']).resolve()
        if not self.base.is_relative_to((self.root/'cache/pplx_choice').resolve()):
            raise ValueError('Pplx cache must have its own provider namespace')
        self.directory=self.base/self.identity
        self.replay_only=replay_only
        self.probe=probe or self._probe
        self.client=client
        self.budget=budget or NativeBudget(self.root,c)
        self.api_calls=self.cache_hits=0
        if not replay_only:
            self.check_identity()

    def _probe(self):
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(self.config['base_url']+'/v1/models',timeout=10) as stream:
            return json.load(stream)

    def check_identity(self):
        entries=[x for x in self.probe()['models'] if x.get('name')==self.config['model']]
        if len(entries)!=1:
            raise ValueError('Missing or ambiguous native model')
        for key,value in self.config['expected_model_info'].items():
            if entries[0].get(key)!=value:
                raise ValueError('Model identity drift: '+key)

    def fits(self,state,questions):
        self.budget.measure(state,questions)
        return True

    def ask(self,state,questions,phase):
        if phase!='choice_whole_pool' or list(questions)!=['order'] or len(questions['order']['criteria'])!=193:
            raise ValueError('Expected the unchanged one-question193 option payload')
        context=self.budget.measure(state,questions)
        if not self.replay_only:
            self.check_identity()
        payload=dict(state=state,questions=questions)
        key=ordered_digest(payload)
        path=self.directory/ordered_digest(questions)/(key+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.with_suffix('.lock').open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            if path.exists():
                record=json.loads(path.read_text())
                checksum=record.pop('record_sha256',None)
                if checksum!=digest(record) or record.get('provider_identity')!=self.identity or ordered_digest(record.get('payload'))!=key:
                    raise ValueError('Corrupt, foreign or mismatched local cache')
                answers=validate_response(record['response'],questions,self.config['model'])
                self.cache_hits+=1
                return answers
            if self.replay_only:
                raise FileNotFoundError('No native cache for this exact request')
            if self.client is None:
                from typesafe_sdk import TypeSafeClient,RetryPolicy
                self.client=TypeSafeClient(api_key='local',base_url=self.config['base_url'],model=self.config['model'],
                    timeout=240,retry=RetryPolicy(max_retries=0))
            from typesafe_sdk import Choice
            typed={k:Choice(**{a:b for a,b in v.items() if a!='type'}) for k,v in questions.items()}
            attempt=self.directory/'attempts'/(uuid.uuid4().hex+'.json')
            event=dict(status='started',payload_sha256=key,started_unix=time.time())
            atomic(attempt,event)
            try:
                with (self.base/'inference.lock').open('a') as single:
                    fcntl.flock(single,fcntl.LOCK_EX)
                    self.check_identity();begun=time.monotonic();self.api_calls+=1
                    response=self.client.system_one(state=state,questions=typed).model_dump(mode='json')
                    seconds=time.monotonic()-begun
                    self.check_identity()
                if response.get('truncated') or response['usage'].get('sequences',1)!=1:
                    raise ValueError('Native full-pool request was truncated or split')
                answers=validate_response(response,questions,self.config['model'])
                normalized(answers['order']['probabilities'])
                record=dict(provider_identity=self.identity,payload=payload,response=response,context=context,seconds=seconds)
                record['record_sha256']=digest(record)
                atomic(path,record)
                event.update(status='passed',seconds=seconds)
                atomic(attempt,event)
                return answers
            except Exception as error:
                event.update(status='failed',error=type(error).__name__+': '+str(error));atomic(attempt,event)
                raise


def normalized(raw):
    if not raw or any(type(v) not in [int,float] or not math.isfinite(v) or not 0<=v<=1 for v in raw.values()):
        raise ValueError('Invalid native probabilities')
    total=math.fsum(raw.values())
    if abs(total-1)>1e-6:
        raise ValueError('Unexpected probability mass from native float output')
    return {k:v/total for k,v in raw.items()}


class Router:
    def __init__(self,root=ROOT,*,replay_only=False):
        import numpy as np
        from jev_specific_choice import load_choice_cards
        self.root=Path(root)
        self.cards,self.metadata,self.sources=load_choice_cards(self.root)
        self.question=choice_question(self.cards)
        assert self.question==json.loads((self.root/'reports/jev_frozen_kernel075_full20_v3/question.json').read_text())
        self.backend=Backend(self.root,replay_only=replay_only)
        self.kernel=np.load(self.root/'reports/parameter_dpp_v1/parameter_kernel.npy')
        self.registry=json.loads((self.root/'reports/parameter_dpp_v1/adapter_registry.json').read_text())
        self.ids=[r['expert_id'] for r in self.registry]
        assert set(self.ids)==set(self.cards)
        assert all(self.metadata['local_indices'][eid]==i for i,eid in enumerate(self.ids))

    def route(self,request):
        from jev_specific_choice import ask_choice
        from parameter_dpp_quality_floor import select
        from choice_kernel_weights import compute
        from kernel_weight_temperature import coefficients
        raw=ask_choice(self.backend,request,self.cards)
        p=normalized(raw['probabilities'])
        selected=select(p,self.kernel,self.ids,beta=.95)
        mixture=compute(p,self.kernel,self.ids,selected['indices'],'kernel')
        mixture['weights']=coefficients(mixture['conditional_novelty'],mixture['weights'],.75)
        import numpy as np
        sub=self.kernel[np.ix_(mixture['indices'],mixture['indices'])]
        nu=1/np.diag(np.linalg.inv(sub))
        log=np.log(nu/(1+nu))/.75
        independent=np.exp(log-log.max());independent/=independent.sum()
        assert np.allclose(independent,mixture['weights'],atol=1e-11,rtol=1e-10)
        mixture.update(method_version=VERSION,weight_temperature=.75,selection_logdet=selected['logdet'])
        return dict(method_version=VERSION,request_sha256=digest(request),provider_identity=self.backend.identity,
            raw_choice=raw,dpp_probabilities=p,mixture=mixture,
            backend_stats=dict(api_calls=self.backend.api_calls,cache_hits=self.backend.cache_hits))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--request-file',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--replay-only',action='store_true')
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output')
    decision=Router(replay_only=args.replay_only).route(args.request_file.read_text())
    atomic(args.output,decision)
    print(json.dumps(dict(output=str(args.output),k=decision['mixture']['k'],stats=decision['backend_stats'])))
