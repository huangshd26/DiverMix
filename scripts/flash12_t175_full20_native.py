"""GPU0-only, batch1 native BF16 Flash Choice; full inputs, immutable resumable cache."""
import gzip
import sys
import time
from pathlib import Path

from flash12_t175_full20 import *


def save_choice(key, probabilities, question_hash, **metadata):
    value = dict(choice_key=key, native_probabilities=probabilities,
                 question_ordered_sha256=question_hash, native_temperature=T0,
                 revision='9ff7cf9838e59df461c276b7699d56b244d2af58', **metadata)
    value['record_sha256'] = digest(value)
    validate_choice(value, key, question_hash)
    atomic(OUT / 'native_choices' / (key + '.json'), value)


def main():
    import torch
    from transformers import AutoProcessor
    verify(); assert os.environ['JEV_PHYSICAL_GPU'] == '0'
    assert torch.cuda.device_count() == 1 and torch.__version__ == '2.7.1+cu118'
    assert __import__('transformers').__version__ == '5.17.0'
    checkpoint = ROOT / 'models/pplx-decider-flash-v1.2'
    manifest = read(checkpoint / 'download_manifest.json')
    assert manifest['complete'] and not manifest['quantized']
    assert manifest['revision'] == '9ff7cf9838e59df461c276b7699d56b244d2af58'
    work = Path('/model'); work.mkdir(exist_ok=True)
    atomic(OUT / 'choice_status.json', dict(stage='restore_exact_native_weights', completed=0, expected=55020, updated_unix=time.time()))
    for name, h in manifest['native_file_sha256'].items():
        assert file_sha(checkpoint / name) == h, name
        dest = work / name; dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(checkpoint / name, dest)
    for entry in manifest['weights']:
        dest = work / entry['file']
        with gzip.open(checkpoint / entry['stored'], 'rb') as src, dest.open('wb') as dst:
            shutil.copyfileobj(src, dst, length=8 << 20)
        assert dest.stat().st_size == entry['raw_bytes'] and file_sha(dest) == entry['sha256']
        print('RESTORED_NATIVE_BF16', entry['file'], flush=True)
    sys.path.insert(0, str(work / 'source/src'))
    from pplx_decider import Decider
    from pplx_decider.protocol import Encoder
    config = read(work / 'decision_config.json')
    encoder = Encoder(AutoProcessor.from_pretrained(work), config['codes'])
    question = read(OUT / 'question.json'); qhash = ordered_digest(question)
    jobs = rows(OUT / 'unique_choice_inputs.jsonl')
    reuse = read(OUT / 'reused_choices.json')
    (OUT / 'native_choices').mkdir(exist_ok=True)
    by_key = {j['choice_key']: j for j in jobs}
    for key, ref in reuse.items():
        path = OUT / 'native_choices' / (key + '.json')
        if path.exists():
            validate_choice(read(path), key, qhash); continue
        source = ref['source']; old = read(ROOT / source['cache_reference'])
        assert file_sha(ROOT / source['cache_reference']) == source['cache_sha256']
        assert old['payload'] == dict(state={'request': by_key[key]['request']}, questions=question)
        save_choice(key, old['response']['answers']['order']['probabilities'], qhash,
                    reused=True, source=source, usage=dict(old['response']['usage'], sequences=1), original_request_id=ref['old_request_id'])
    # Tokenize complete rendered states cheaply before the expensive full-card forwards.
    # Exact native encoding is checked for the longest candidates now and every formal request later.
    atomic(OUT / 'choice_status.json', dict(stage='CPU_full_state_length_scan', completed=1200, expected=55020, updated_unix=time.time()))
    tokenizer = encoder.processor.tokenizer
    lengths = []
    for start in range(0, len(jobs), 128):
        subset = jobs[start:start+128]
        texts = [encoder._text({'request': j['request']}) for j in subset]
        encoded = tokenizer(texts, add_special_tokens=False, return_length=True)
        lengths.extend(zip([j['choice_key'] for j in subset], encoded['length']))
    longest = sorted(lengths, key=lambda x:x[1], reverse=True)[:64]
    candidates = []
    for key, n in longest:
        payload = dict(state={'request': by_key[key]['request']}, questions=question)
        chunk = encoder.plan(payload, 65536)
        assert len(chunk) == 1
        candidates.append(dict(choice_key=key, state_tokens=int(n), input_tokens=chunk[0].length))
    candidates.sort(key=lambda r:r['input_tokens'], reverse=True)
    atomic(OUT / 'length_preflight.json', dict(passed=True, full_states_scanned=55020,
           exact_longest_candidates=candidates, native_limit=65536,
           all_formal_inputs_will_be_checked_individually=True, input_truncated=False))
    atomic(OUT / 'choice_status.json', dict(stage='load_native_BF16_GPU0', completed=1200, expected=55020, updated_unix=time.time()))
    del encoder
    decider = Decider.from_pretrained(work, device='cuda', fast=False, max_length=65536, cpu_threads=8)
    assert decider.temperature == T0 and decider.fast is None
    captured = []
    def forward(job):
        request = dict(state={'request': job['request']}, questions=question)
        chunk = decider.encoder.plan(request, 65536)
        assert len(chunk) == 1
        torch.cuda.reset_peak_memory_stats(); begun = time.monotonic()
        logits = decider.reference_logits(chunk)[0]
        assert len(logits) == 1 and len(logits[0]) == 193
        response = decider._respond(request, {'order': logits[0]}, chunk, T0)
        torch.cuda.synchronize()
        return response, dict(native_logits=logits[0], seconds=time.monotonic()-begun,
                   input_ids_sha256=hashlib.sha256(chunk[0].input_ids.numpy().tobytes()).hexdigest(),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    # Historical exact probability replay: catches changed dtype, kernels, prompt, order and checkpoint.
    sample = sorted(reuse, key=lambda k:len(by_key[k]['request']))
    gate_keys = list(dict.fromkeys([sample[0], sample[len(sample)//2], sample[-1]]))
    for key in gate_keys:
        response, evidence = forward(by_key[key]); old = read(OUT / 'native_choices' / (key + '.json'))
        assert response['answers']['order']['probabilities'] == old['native_probabilities'], ('Historical native probabilities differ', key)
        captured.append(dict(choice_key=key, historical_native_probabilities_bitwise_equal=True, **evidence))
    key = candidates[0]['choice_key']
    response, evidence = forward(by_key[key])
    # Repeat actual longest candidate; ensure native full-input BF16 determinism and capacity.
    again, repeat = forward(by_key[key])
    assert response == again and evidence['native_logits'] == repeat['native_logits']
    if key not in reuse:
        save_choice(key, response['answers']['order']['probabilities'], qhash,
                    reused=False, usage=response['usage'], **evidence)
    else:
        assert response['answers']['order']['probabilities'] == read(OUT / 'native_choices' / (key + '.json'))['native_probabilities']
    atomic(OUT / 'native_gate.json', dict(passed=True, physical_gpu=0, batch_size=1,
           fast=False, native_BF16=True, truncation=False, question_not_split=True,
           historical_replays=captured, longest_candidate=candidates[0], longest_repeat_logits_identical=True,
           longest_peak_reserved_bytes=max(evidence['peak_reserved_bytes'], repeat['peak_reserved_bytes']),
           memory_optimization_applied=False))
    print('NATIVE_GATE_PASSED', candidates[0], flush=True)
    begun = time.monotonic(); new_completed = 0; all_seconds = []
    for index, job in enumerate(jobs):
        stop(); key = job['choice_key']; path = OUT / 'native_choices' / (key + '.json')
        if path.exists():
            validate_choice(read(path), key, qhash)
        else:
            response, evidence = forward(job)
            save_choice(key, response['answers']['order']['probabilities'], qhash,
                        reused=False, usage=response['usage'], **evidence)
            new_completed += 1; all_seconds.append(evidence['seconds'])
        if index % 10 == 0 or index == len(jobs)-1:
            completed = sum(1 for _ in (OUT / 'native_choices').glob('*.json'))
            remaining = 55020-completed
            mean = statistics.mean(all_seconds[-100:]) if all_seconds else None
            atomic(OUT / 'choice_status.json', dict(stage='native_Choice_GPU0', complete=False,
                   completed=completed, expected=55020, remaining=remaining, new_calls_this_process=new_completed,
                   elapsed_seconds=time.monotonic()-begun, recent_mean_forward_seconds=mean,
                   estimated_remaining_choice_seconds=mean*remaining if mean else None,
                   physical_gpu=0, batch_size=1, updated_unix=time.time()))
            print('CHOICE_PROGRESS', completed, '/', 55020, 'recent_seconds', mean, flush=True)
    files = {}; reused_count = 0; tokens = []; peaks = []
    for job in jobs:
        path = OUT / 'native_choices' / (job['choice_key'] + '.json'); d = read(path)
        p = validate_choice(d, job['choice_key'], qhash)
        assert list(p) == list(question['order']['criteria'])
        assert d['usage']['sequences'] == 1 and d['usage']['input_tokens'] <= 65536
        reused_count += bool(d['reused']); tokens.append(d['usage']['input_tokens'])
        if not d['reused']:peaks.append(d['peak_reserved_bytes'])
        files[path.name] = file_sha(path)
    assert len(files) == 55020 and reused_count == 1200
    atomic(OUT / 'native_manifest.json', dict(files=files))
    atomic(OUT / 'choice_audit.json', dict(passed=True, unique_choices=55020,
           native_reused=1200, native_new=53820, native_temperature=T0,
           calibrated_choice_temperature=1.75, full_input_tokens_min=min(tokens), full_input_tokens_max=max(tokens),
           peak_reserved_bytes=max(peaks), full193_options=True, batch_size=1,
           physical_gpu=0, truncation=False, native_manifest_sha256=file_sha(OUT / 'native_manifest.json')))
    atomic(OUT / 'choice_status.json', dict(stage='complete', complete=True, completed=55020, expected=55020, updated_unix=time.time()))
    print('NATIVE_CHOICE55020_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
