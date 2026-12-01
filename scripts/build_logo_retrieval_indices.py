"""Reconstruct all-260-expert baseline indices with released official encoders."""
import gc
import hashlib
import json
from pathlib import Path
import random
import time

import huggingface_hub
import numpy as np
import torch

# SentenceTransformers 2.2.2 imports this removed API. All assets are already
# pinned locally; prohibit a legacy remote download rather than emulate its cache.
def offline_legacy_download(*args, **kwargs):
    raise RuntimeError('Legacy remote download disabled; use the pinned local model directory')
if not hasattr(huggingface_hub,'cached_download'):
    huggingface_hub.cached_download=offline_legacy_download

from sentence_transformers import SentenceTransformer
from InstructorEmbedding import INSTRUCTOR

ROOT=Path('/workspace')
OUT=ROOT/'data/logo_indices'
INSTRUCTION='Represent the sentence for similar task retrieval: '

def atomic(path,value):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temp.replace(path)

def samples():
    mapping=json.loads((ROOT/'reports/logo_reproduction/flan_file_mapping.json').read_text())
    tasks=sorted(mapping['mapping'])
    texts=[];records=[]
    for task in tasks:
        path=ROOT/'data/logo/flanv2_raw'/mapping['mapping'][task]
        rows=[json.loads(line) for line in path.read_text().split('\n') if line.strip()]
        order=list(range(len(rows)));random.Random(0).shuffle(order)
        train=order[:int(len(order)*0.8)]
        assert train,task
        chosen=random.Random(0).sample(train,min(100,len(train)))
        inputs=[rows[i]['inputs'] for i in chosen]
        assert all(isinstance(v,str) for v in inputs)
        texts.append(inputs)
        records.append({'task':task,'file':str(path.relative_to(ROOT)),
                        'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'population':len(rows),'reconstructed_training_population':len(train),
                        'sample_indices':chosen,'retriever_indices':chosen[:20]})
    return tasks,texts,records

def encode(model,texts,instructor=False):
    inputs=[[INSTRUCTION,s] for s in texts] if instructor else texts
    with torch.inference_mode():
        result=model.encode(inputs,batch_size=8,show_progress_bar=False,convert_to_numpy=True,
                            normalize_embeddings=True)
    assert result.ndim==2 and np.isfinite(result).all()
    return result.astype(np.float32)

def run():
    assert torch.cuda.device_count()==1, 'Expose physical GPU1 only for index encoding'
    OUT.mkdir(exist_ok=True,parents=True)
    tasks,texts,records=samples()
    atomic(OUT/'samples.json',{'task_order':tasks,'source_repository':'lorahub/flanv2',
          'source_revision':'8d99dfbac3efbb2b174f627aeb149f94b9d74761',
          'seed':0,'partition':'Reconstructed seeded 80/10/10 partition; use only training partition',
          'sbert_samples_per_expert':100,'retriever_samples_per_expert':20,'records':records,
          'differences':'Original LoGo sample indices, exact SBERT encoder and 260-expert retriever index are not published.'})
    specs=[('adaptersoup',ROOT/'models/AdapterSoup-sbert',False),
           ('loraretriever',ROOT/'models/LoRARetriever-instructor',True)]
    matrix=json.loads((ROOT/'reports/logo_reproduction/llama_experiment_matrix.json').read_text())
    datasets=list(dict.fromkeys(r['dataset'] for r in matrix['main_table1']))
    datasets+=['code_x_glue.refinement_small','code_x_glue.translate_java-cs','code_x_glue.translate_cs-java',
               'code_x_glue.text_java','code_x_glue.text_python']
    for name,path,instructor in specs:
        directory=OUT/name;directory.mkdir(exist_ok=True)
        atomic(OUT/'status.json',{'status':'running','encoder':name,'stage':'loading_encoder'})
        model=INSTRUCTOR(str(path),device='cuda:0') if instructor else SentenceTransformer(str(path),device='cuda:0')
        model.eval()
        centroid_path=directory/'centroids.npy'
        if not centroid_path.exists():
            centroids=[]
            for i,inputs in enumerate(texts):
                subset=inputs[:20] if instructor else inputs
                embedded=encode(model,subset,instructor)
                # Official LoRARetriever: IndexFlatIP over mean sample embeddings;
                # do not renormalize the mean and change its scoring rule.
                centroids.append(embedded.mean(axis=0))
                if (i+1)%20==0:print(name,'indexed experts',i+1,'/260',flush=True)
            np.save(centroid_path,np.stack(centroids))
        complete=[];pending=[]
        for dataset in datasets:
            input_path=ROOT/'data/logo'/Path(*dataset.split('.',1))/'test.jsonl'
            if not input_path.exists():pending.append(dataset);continue
            output=directory/(dataset+'.npy');meta=directory/(dataset+'.json')
            digest=hashlib.sha256(input_path.read_bytes()).hexdigest()
            if output.exists() and meta.exists():
                assert json.loads(meta.read_text())['input_sha256']==digest
                complete.append(dataset);continue
            inputs=[json.loads(line)['context'] for line in input_path.read_text().split('\n') if line.strip()]
            started=time.time()
            vectors=encode(model,inputs,instructor)
            np.save(output,vectors)
            atomic(meta,{'dataset':dataset,'input_sha256':digest,'samples':len(inputs),
                   'encoding_seconds':time.time()-started,'shape':list(vectors.shape),
                   'purpose':'Quality evaluation cache; not an end-to-end latency measurement'})
            complete.append(dataset)
            print(name,'encoded complete split',dataset,len(inputs),flush=True)
        atomic(directory/'status.json',{'status':'complete' if not pending else 'pending_datasets',
               'expert_count':260,'completed_query_splits':complete,'pending_query_splits':pending})
        del model
        gc.collect();torch.cuda.empty_cache()
    atomic(OUT/'status.json',{'status':'indices_prepared','note':'Check each encoder status for any query split still awaiting full dataset preparation.'})

if __name__=='__main__':run()
