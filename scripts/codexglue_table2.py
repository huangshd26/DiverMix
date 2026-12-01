"""Frozen CodeXGLUE Table 2 inputs and resumable, per-method GPU streams."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from run_logo_baselines_v2 import Evaluation, atomic, jsonl, read, sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/codexglue_table2_v1'
ASSETS = ROOT / 'reports/logo193_amazon2k20_bf16'
CHOICE = ROOT / 'reports/jev_frozen_kernel075_full20_v3'
KERNEL = ROOT / 'reports/parameter_dpp_v1'
TASKS = ['code_x_glue.' + name for name in (
    'refinement_small', 'translate_java-cs', 'translate_cs-java', 'text_java', 'text_python')]
METHODS = ['base', 'loraretriever', 'logo_norm', 'logo_entropy', 'divermix_jev']


def source(task):
    return ROOT / 'data/logo' / Path(*task.split('.', 1)) / 'test.jsonl'


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare():
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(ROOT / 'models/Llama-3.1-8B/tokenizer.json'))
    old = read(ASSETS / 'protocol.json')
    registry = read(KERNEL / 'adapter_registry.json')
    pool = read(ROOT / 'reports/logo193_12family_bbh8/pool.json')['experts']
    ids = [x['expert_id'] for x in registry]
    assert ids == [x['expert_id'] for x in pool] and len(ids) == 193
    assert [x['asset_sha256'] for x in registry] == [x['asset_sha256'] for x in pool]
    assert set(ids) == set(read(CHOICE / 'choice_cards.json'))
    assets = [KERNEL / n for n in ('adapter_registry.json', 'parameter_kernel.npy', 'kernel_validation.json')]
    assets += [CHOICE / n for n in ('choice_cards.json', 'api_protocol.json', 'question.json')]
    assets += [ROOT / 'scripts' / n for n in (
        'codexglue_table2.py', 'codexglue_table2_choice.py', 'run_logo_baselines_v2.py',
        'run_logo_v2_variants.py', 'logo193_bf16_runtime.py', 'logo_bf16_runtime.py',
        'logo_author_eval_protocol.py', 'run_jev_frozen_full20_v3.py', 'jev_specific_choice.py',
        'jev_semantic_backend.py', 'jev_semantic_router.py','parameter_dpp_quality_floor.py',
        'parameter_dpp_refinement.py','choice_kernel_weights.py','kernel_weight_temperature.py',
        'build_logo_retrieval_indices.py')]
    assets += [ROOT / 'docs/paper/experiments/codexglue_table2/plan.md', ROOT / 'vendor/LoGo/utils/model.py',
               ROOT / 'configs/jev_choice_dpp_kernel_tw075_v1.json', ROOT / 'reports/logo193_12family_bbh8/pool.json',
               ROOT / 'models/Llama-3.1-8B/download_manifest.json',ROOT / 'models/LoRARetriever-instructor/download_manifest.json']
    assets += [ASSETS / 'indices' / n for n in ('samples.json','centroids.npy')]
    assert np.load(ASSETS / 'indices/centroids.npy').shape == (193,768)
    samples, hashes, probes, texts = {}, {}, {}, {}
    for task in TASKS:
        path = source(task)
        meta = read(path.with_name('reconstruction.json'))
        data = jsonl(path)
        samples[task], hashes[task] = len(data), sha(path)
        assert meta['output_sha256']['test'] == hashes[task] and meta['evaluation_samples'] == len(data)
        idx = ROOT / 'data/logo_indices/loraretriever' / task
        vector = Path(str(idx)+'.npy')
        idxmeta = Path(str(idx)+'.json')
        assert read(idxmeta)['input_sha256'] == hashes[task]
        arr = np.load(vector, mmap_mode='r')
        assert arr.shape == (len(data),768) and arr.dtype == np.float32 and np.isfinite(arr).all()
        assets += [path.with_name('reconstruction.json'), vector, idxmeta]
        lengths = []
        for row in data:
            text = row['context']
            texts[key(text)] = text
            lengths.append(len(tokenizer.encode(text).ids))
        probes[task] = [0, lengths.index(max(lengths))]
    assert sum(samples.values()) == 33708 and len(texts) == 33700
    protocol = dict(datasets=TASKS, methods=METHODS, samples=samples, data_root='data/logo',
                    data_sha256=hashes, retrieval_index_root=str((ASSETS/'indices').relative_to(ROOT)),
                    generation=old['generation'],precision=old['precision'],preflight_rows=probes,
                    source_sha256={str(p.relative_to(ROOT)):sha(p) for p in assets},
                    unique_contexts=len(texts),seed=0, gpu_ids=[0,1],
                    inference_image='sha256:29d592e813ac9739788f678c85e8da3344a784f5a661765adef061b672e78ecb')
    if (OUT/'protocol.json').exists():
        assert read(OUT/'protocol.json') == protocol
    else:
        atomic(OUT/'protocol.json',protocol)


class TableEvaluation(Evaluation):
    def reset(self):
        super().reset()
        if self.method.startswith('logo_'):
            self.runtime.activate(list(range(193)))

    def retrieve(self,dataset,index):
        if self.method == 'divermix_jev':
            if dataset not in self.retrieval:
                self.retrieval[dataset] = [key(row['context']) for row in jsonl(source(dataset))]
            cache = read(OUT/'routes'/(self.retrieval[dataset][index]+'.json'))
            assert cache['protocol_sha256'] == sha(OUT/'protocol.json')
            return cache['indices'],cache['weights'],[]
        if dataset not in self.retrieval:
            directory = ROOT/'data/logo_indices/loraretriever'
            self.retrieval[dataset] = np.load(directory/(dataset+'.npy'),mmap_mode='r')
        return super().retrieve(dataset,index)

    def predict(self,row,index):
        if self.method.startswith('logo_'):
            from run_logo_v2_variants import Evaluation as LoGo
            return LoGo.predict(self,row,index)
        return super().predict(row,index)


def run(method):
    import torch
    from logo193_bf16_runtime import Runtime193
    from logo_author_eval_protocol import load_author_scorer
    protocol = read(OUT/'protocol.json')
    for name,h in protocol['source_sha256'].items():
        assert sha(ROOT/name)==h,name
    assert torch.cuda.device_count()==1
    scorer=load_author_scorer(ROOT)
    task=TASKS[0]
    assert scorer('', 'a b c d',task)==0 and scorer('a b c d','a b c d',task)==1
    runtime=Runtime193()
    assert runtime.model.generation_config.eos_token_id==128001
    if method=='divermix_jev':
        assert read(OUT/'choice_complete.json')['count']==33700
    check=OUT/'preflight'/method
    check.mkdir(parents=True,exist_ok=True)
    if not (check/'passed.json').exists():
        engine=TableEvaluation(OUT,method,runtime,scorer)
        engine.reset()
        for task in TASKS:
            rows=jsonl(source(task))
            for index in protocol['preflight_rows'][task]:
                record=engine.predict(dict(rows[index],_dataset=task),index)
                assert record['input_tokens']<=2048 and record['generated_tokens']<=256
                assert len(record['indices'])==(0 if method=='base' else 20) if method!='divermix_jev' else record['indices']
        smoke=dict(protocol,smoke_only=True,datasets=[TASKS[0]],samples={TASKS[0]:2})
        outputs=[]
        for name in ('continuous','resume'):
            folder=check/name
            atomic(folder/'protocol.json',smoke)
            engine=TableEvaluation(folder,method,runtime,scorer)
            if name=='resume' and not (folder/method/TASKS[0]/'complete.json').exists():
                assert not engine.evaluate(TASKS[0],0,stop_after=1)
                torch.rand(5,device='cuda')
                runtime.activate([])
                engine=TableEvaluation(folder,method,runtime,scorer)
            assert engine.evaluate(TASKS[0],0)
            root=folder/method/TASKS[0]
            outputs.append(([{k:v for k,v in r.items() if k!='seconds'} for r in jsonl(root/'records.jsonl')],
                            torch.load(root/'end_state.pt',map_location='cpu',weights_only=True)))
        (r,a),(s,b)=outputs
        assert r==s and torch.equal(a['cpu_rng'],b['cpu_rng']) and torch.equal(a['cuda_rng'],b['cuda_rng'])
        assert all(a[k]==b[k] for k in ('active','numpy_rng','python_rng'))
        atomic(check/'passed.json',dict(passed=True,protocol_sha256=sha(OUT/'protocol.json')))
    assert read(check/'passed.json')['protocol_sha256']==sha(OUT/'protocol.json')
    engine=TableEvaluation(OUT,method,runtime,scorer)
    for position,task in enumerate(TASKS):
        assert engine.evaluate(task,position)
    atomic(OUT/method/'done.json',dict(samples=33708,protocol_sha256=sha(OUT/'protocol.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare',*METHODS])
    stage=parser.parse_args().stage
    if stage=='prepare':
        prepare()
    else:
        run(stage)
