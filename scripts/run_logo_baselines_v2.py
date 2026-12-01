"""Ordered, resumable Base/LoRARetriever evaluation on frozen v2 inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path('/workspace')
DEFAULT_OUT = ROOT/'reports/logo_llama_v2_base_retriever'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    # Literal Unicode line separators inside JSON strings are NOT delimiters.
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def save_state(path, value):
    import torch
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


class Evaluation:
    def __init__(self, out, method, runtime=None, scorer=None):
        import torch
        import numpy as np
        self.out, self.method = out, method
        self.protocol = read(out/'protocol.json')
        assert method in self.protocol['methods']
        self.protocol_hash = sha(out/'protocol.json')
        if runtime is None:
            from logo_baseline_runtime import Runtime
            runtime = Runtime(method)
        self.runtime = runtime
        if scorer is None:
            from logo_author_eval_protocol import load_author_scorer
            scorer = load_author_scorer(ROOT)
        self.scorer = scorer
        self.torch, self.np = torch, np
        self.retrieval = {}
        if method == 'loraretriever':
            self.index_dir = ROOT/self.protocol['retrieval_index_root']
            self.centroids = np.load(self.index_dir/'centroids.npy')
            order = read(self.index_dir/'samples.json')['task_order']
            assert order == [name.removeprefix('flanv2.') for name in self.runtime.pool.names]

    def snapshot(self, **metadata):
        n = self.np.random.get_state()
        return dict(cpu_rng=self.torch.get_rng_state(), cuda_rng=self.torch.cuda.get_rng_state(),
                    python_rng=random.getstate(), numpy_rng=[n[0], n[1].tolist(), n[2], n[3], n[4]],
                    active=list(self.runtime.active), protocol_sha256=self.protocol_hash,
                    method=self.method, **metadata)

    def restore(self, state):
        assert state['protocol_sha256'] == self.protocol_hash and state['method'] == self.method
        self.torch.set_rng_state(state['cpu_rng'])
        self.torch.cuda.set_rng_state(state['cuda_rng'])
        random.setstate(state['python_rng'])
        n = state['numpy_rng']
        self.np.random.set_state((n[0], self.np.asarray(n[1], dtype=self.np.uint32), n[2], n[3], n[4]))
        self.runtime.activate(state['active'])

    def reset(self):
        random.seed(0)
        self.np.random.seed(0)
        self.torch.manual_seed(0)
        self.torch.cuda.manual_seed(0)
        self.torch.backends.cudnn.deterministic = True
        self.torch.backends.cudnn.benchmark = False
        self.runtime.activate([])

    def retrieve(self, dataset, index):
        if dataset not in self.retrieval:
            meta = read(self.index_dir/(dataset+'.json'))
            assert meta['input_sha256'] == self.protocol['data_sha256'][dataset]
            self.retrieval[dataset] = self.np.load(self.index_dir/(dataset+'.npy'), mmap_mode='r')
        scores = self.torch.from_numpy(self.centroids@self.retrieval[dataset][index])
        values, indices = self.torch.topk(scores, 20)
        return indices.tolist(), [1/20]*20, scores.tolist()

    def predict(self, row, index):
        with self.torch.inference_mode():
            runtime = self.runtime
            ids = runtime.ids(row['context'])
            active = list(runtime.active)
            if self.method == 'base':
                indices, weights, scores = [], [], []
            else:
                indices, weights, scores = self.retrieve(row['_dataset'], index)
            runtime.activate(indices, weights)
            # Source-compatible continuous RNG: never reseed per request.
            # Runtime.generate is a benchmark API that reseeds, so bypass it.
            output = runtime.model.generate(input_ids=ids, max_new_tokens=256,
                        do_sample=True, temperature=.6, top_p=.9, top_k=50,
                        pad_token_id=runtime.tokenizer.pad_token_id, stopping_criteria=None)
            tokens = output[0, ids.shape[1]:].cpu().tolist()
            text = runtime.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            prediction = (text.splitlines() or [text])[0]
            self.torch.cuda.synchronize()
            from logo_author_eval_protocol import batch1_label
            return dict(index=index, prediction=prediction,
                        score=self.scorer(prediction, batch1_label(row['completion']), row['_dataset']),
                        indices=indices, weights=weights, routing_scores=scores,
                        previous_active=active, output_tokens=tokens, generated_tokens=len(tokens),
                        input_tokens=ids.shape[1], input_ids_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest())

    def evaluate(self, dataset, position, stop_after=None):
        directory = self.out/self.method/dataset
        directory.mkdir(parents=True, exist_ok=True)
        source = ROOT/self.protocol['data_root']/Path(*dataset.split('.', 1))/'test.jsonl'
        assert sha(source) == self.protocol['data_sha256'][dataset]
        rows = jsonl(source)
        if self.protocol.get('smoke_only'):
            rows = rows[:self.protocol['samples'][dataset]]
        assert len(rows) == self.protocol['samples'][dataset]
        expected_predecessor = None
        if position:
            previous = self.out/self.method/self.protocol['datasets'][position-1]
            assert (previous/'complete.json').exists(), 'Previous full split is incomplete'
            expected_predecessor = sha(previous/'end_state.pt')
        if (directory/'complete.json').exists():
            complete = read(directory/'complete.json')
            assert complete['protocol_sha256'] == self.protocol_hash
            assert complete['input_sha256'] == sha(source)
            assert complete['records_sha256'] == sha(directory/'records.jsonl')
            assert complete['end_state_sha256'] == sha(directory/'end_state.pt')
            assert complete['predecessor_end_state_sha256'] == expected_predecessor
            assert complete['samples'] == len(rows)
            return True
        checkpoint = directory/'checkpoint.pt'
        count, offset, begun = 0, 0, time.time()
        if checkpoint.exists():
            state = self.torch.load(checkpoint, map_location='cpu', weights_only=True)
            assert state['dataset'] == dataset
            assert state['predecessor_end_state_sha256'] == expected_predecessor
            self.restore(state)
            count, offset, begun = state['completed'], state['offset'], state['begun_unix']
        elif position:
            self.restore(self.torch.load(previous/'end_state.pt', map_location='cpu', weights_only=True))
        else:
            self.reset()
        records_path = directory/'records.jsonl'
        assert 0 <= count <= len(rows)
        if offset:
            assert records_path.exists() and records_path.stat().st_size >= offset
        with records_path.open('r+b' if records_path.exists() else 'w+b') as stream:
            stream.truncate(offset)
            stream.seek(offset)
            for index in range(count, len(rows)):
                started = time.time()
                result = self.predict(dict(rows[index], _dataset=dataset), index)
                result['seconds'] = time.time()-started
                stream.write((json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n').encode())
                if (index+1) % 10 == 0 or index+1 == len(rows) or index+1 == stop_after:
                    stream.flush()
                    os.fsync(stream.fileno())
                    state = self.snapshot(dataset=dataset, completed=index+1, offset=stream.tell(),
                            begun_unix=begun, predecessor_end_state_sha256=expected_predecessor)
                    save_state(checkpoint, state)
                    total = sum(self.protocol['samples'][d] for d in self.protocol['datasets'][:position])+index+1
                    atomic(self.out/self.method/'status.json', dict(status='running', dataset=dataset,
                            completed_samples=index+1, expected_samples=len(rows), total_completed=total,
                            total_expected=sum(self.protocol['samples'].values()), updated_unix=time.time()))
                    print('PROGRESS', self.method, dataset, f'{index+1}/{len(rows)}', flush=True)
                if stop_after is not None and index+1 >= stop_after:
                    return False
        records = jsonl(records_path)
        assert [r['index'] for r in records] == list(range(len(rows)))
        values = [r['score'] for r in records]
        average = {k:sum(v[k] for v in values)/len(values) for k in values[0]} if isinstance(values[0], dict) else sum(values)/len(values)
        save_state(directory/'end_state.pt', self.snapshot(dataset=dataset))
        atomic(directory/'complete.json', dict(status='complete', dataset=dataset, method=self.method,
                samples=len(rows), average=average, input_sha256=sha(source),
                protocol_sha256=self.protocol_hash, records_sha256=sha(records_path),
                end_state_sha256=sha(directory/'end_state.pt'),
                predecessor_end_state_sha256=expected_predecessor, begun_unix=begun,
                completed_unix=time.time(), inference_seconds=sum(r['seconds'] for r in records),
                generated_tokens=sum(r['generated_tokens'] for r in records)))
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', required=True, choices=['base', 'loraretriever'])
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    protocol = read(args.out/'protocol.json')
    assert not protocol.get('smoke_only')
    assert len(protocol['datasets']) == 26 and sum(protocol['samples'].values()) == 61299
    for name, digest in protocol['code_sha256'].items():
        assert sha(args.out/name) == digest, f'Code changed: {name}'
    for name, digest in protocol['retrieval_sha256'].items():
        assert sha(ROOT/protocol['retrieval_index_root']/name) == digest
    atomic(args.out/args.method/'status.json', dict(status='loading', updated_unix=time.time()))
    evaluator = Evaluation(args.out, args.method)
    config = evaluator.runtime.model.generation_config
    assert config.eos_token_id == 128001
    atomic(args.out/args.method/'environment.json', dict(torch=evaluator.torch.__version__,
           transformers=__import__('transformers').__version__, device=evaluator.torch.cuda.get_device_name(0),
           generation_config=config.to_dict(), protocol_sha256=evaluator.protocol_hash))
    for position, dataset in enumerate(protocol['datasets']):
        evaluator.evaluate(dataset, position)
    atomic(args.out/args.method/'done.json', dict(status='complete', datasets=len(protocol['datasets']),
           samples=sum(protocol['samples'].values()), protocol_sha256=evaluator.protocol_hash,
           memory=evaluator.runtime.memory(), completed_unix=time.time()))
    atomic(args.out/args.method/'status.json', dict(status='complete', total_completed=sum(protocol['samples'].values()),
           total_expected=sum(protocol['samples'].values()), updated_unix=time.time()))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise
