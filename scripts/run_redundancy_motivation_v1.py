"""Frozen paired redundancy pilot; isolated outputs, per-request RNG, resumable jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/redundancy_motivation_v1"
DESIGN = ROOT / "docs/paper/experiments/redundancy_motivation"
SOURCE = ROOT / "reports/jev_choice_mixture1200"
PROFILE = "equal_p_gap020_norm125"
METHODS = ["base", "a", "b", "c", "ab", "ac"]
CODE = [
    "scripts/run_redundancy_motivation_v1.py",
    "scripts/logo193_bf16_runtime.py", "scripts/logo_bf16_runtime.py",
    "scripts/jev_replaced20_scoring.py", "scripts/logo193_scoring.py",
    "vendor/LoGo/utils/model.py",
]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def stop():
    if (OUT / "stop_requested.json").exists():
        raise RuntimeError("Own experiment stop requested")


def verify():
    stop()
    p = read(OUT / "protocol.json")
    for name, h in p["source_sha256"].items():
        assert sha(ROOT / name) == h, name
    for name, h in p["files"].items():
        assert sha(OUT / name) == h, name
    return p


def prepare():
    import numpy as np
    if (OUT / "protocol.json").exists():
        print(json.dumps(verify(), ensure_ascii=False))
        return
    pairs = read(DESIGN / "paired_candidates.json")[PROFILE]
    audit = read(DESIGN / "feasibility.json")
    for name, h in audit["source_sha256"].items():
        assert sha(ROOT / name) == h, name
    registry = read(ROOT / "reports/parameter_dpp_v1/adapter_registry.json")
    ids = [r["expert_id"] for r in registry]
    pool = read(ROOT / "reports/logo193_12family_bbh8/pool.json")["experts"]
    assert ids == [r["expert_id"] for r in pool]
    k = np.load(ROOT / "reports/parameter_dpp_v1/parameter_kernel.npy")
    norms = np.load(ROOT / "reports/parameter_dpp_v1/parameter_norms.npy")
    choices = read(ROOT / "reports/kernel_weight_t075_1200_crn/choices.json")
    mapping = read(SOURCE / "mapping.json")
    reqs = {r["request_id"]: r["request"] for r in read(SOURCE / "requests.json")}
    source_protocol = read(SOURCE / "protocol.json")
    references, inputs = {}, {}
    dependencies = {**audit["source_sha256"]}
    for task in sorted({r["task"] for r in pairs}):
        path = SOURCE / "inputs" / Path(*task.split(".", 1)) / "test.jsonl"
        assert sha(path) == source_protocol["data_sha256"][task]
        dependencies[str(path.relative_to(ROOT))] = sha(path)
        data = [json.loads(line) for line in path.read_text().splitlines()]
        for rid, row in zip(mapping[task], data):
            assert row["context"] == reqs[rid]
            references[rid] = dict(task=task, completion=row["completion"])
    pairs = sorted(pairs, key=lambda r: digest(["request-order", r["request_id"]]))
    jobs = []
    for pos, row in enumerate(pairs):
        rid = row["request_id"]
        a, b, c = [ids.index(row[name]) for name in
                   ["anchor", "more_redundant", "less_redundant"]]
        probs = np.array([choices[rid][e] for e in ids])
        assert a == int(probs.argmax()) and len({a, b, c}) == 3
        assert probs[b] == probs[c] and probs[b] >= .1 * probs[a] and probs[b] > 0
        assert k[a, b]**2 - k[a, c]**2 >= .2
        assert max(norms[b], norms[c]) / min(norms[b], norms[c]) <= 1.25
        # Independent reconstruction of the specified tie-break selection.
        candidates = []
        eligible = [i for i in range(193) if i != a and probs[i] > 0
                    and probs[i] >= .1 * probs[a]]
        for offset, i in enumerate(eligible):
            for j in eligible[offset + 1:]:
                if probs[i] != probs[j]:
                    continue
                u, v = (i, j) if k[a, i]**2 >= k[a, j]**2 else (j, i)
                gap = k[a, u]**2 - k[a, v]**2
                ratio = max(norms[u], norms[v]) / min(norms[u], norms[v])
                if gap >= .2 and ratio <= 1.25:
                    candidates.append((-float(probs[u]), float(ratio), -float(gap), u, v))
        assert min(candidates)[-2:] == (b, c)
        inputs[rid] = dict(request=reqs[rid], request_sha256=digest(reqs[rid]),
                           task=row["task"], family=row["family"], shard=pos % 2)
        selections = dict(base=[], a=[a], b=[b], c=[c],
                          ab=sorted([a, b]), ac=sorted([a, c]))
        for seed in [0, 1, 2]:
            rng_seed = int(hashlib.sha256(
                f"redundancy-motivation-v1:{rid}:{seed}".encode()).hexdigest()[:8], 16)
            for method in METHODS:
                indices = selections[method]
                job = dict(job_id=f"{rid}_s{seed}_{method}", request_id=rid,
                           replicate_seed=seed, rng_seed=rng_seed, method=method,
                           indices=indices, weights=[1 / len(indices)] * len(indices) if indices else [],
                           shard=pos % 2)
                jobs.append(job)
    assert len(pairs) == len(inputs) == 204 and len(jobs) == 3672
    assert len({v["request_sha256"] for v in inputs.values()}) == 204, "Cluster duplicate inputs before proceeding"
    assert len({j["job_id"] for j in jobs}) == len(jobs)
    assert len({j["rng_seed"] for j in jobs}) == 612
    references = {rid: references[rid] for rid in inputs}
    for name, obj in [("pairs.json", pairs), ("inputs.json", inputs),
                      ("references.json", references), ("jobs.json", jobs)]:
        save(OUT / name, obj)
    for name in CODE + [
        str((DESIGN / "plan.md").relative_to(ROOT)),
        str((DESIGN / "paired_candidates.json").relative_to(ROOT)),
        str((DESIGN / "feasibility_audit.py").relative_to(ROOT)),
        "reports/logo193_12family_bbh8/pool.json",
        "reports/jev_choice_mixture1200/requests.json",
        "reports/jev_choice_mixture1200/mapping.json",
        "reports/jev_choice_mixture1200/protocol.json",
    ]:
        dependencies[name] = sha(ROOT / name)
    for name in CODE:
        target = OUT / "code_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    save(OUT / "protocol.json", dict(
        version="redundancy-motivation-v1", created_unix=time.time(),
        profile=PROFILE, requests=204, families=9, formal_generations=3672,
        methods=METHODS, seeds=[0, 1, 2], shards=2,
        inference_image=source_protocol["inference_image"],
        analysis_image="sha256:3383d8db9a3c51e397b09fc4f94ff76d6a74967b5c730bb319d94e12a97785f7",
        generation=dict(input_max_tokens=2048, max_new_tokens=256, do_sample=True,
                        temperature=.6, top_p=.9, top_k=50, eos_token_id=128001),
        composition="original BF16 packed sum BA; weights1 or1/2; no norm division",
        rng="sha256(redundancy-motivation-v1:request_id:replicate_seed) first8 hex; reset per job",
        primary="ac-ab; seed means per request; equal subsets within family then equal9 families",
        bootstrap=dict(repetitions=5000, seed=20261119, unit="request; paired within original task"),
        planned_sensitivity="family, anchor, triplet, leave-one-anchor, single-adapter difference, residual bins",
        scope="Historical development pilot, not independent confirmation or causal identification",
        api_calls=0, source_sha256=dependencies,
        files={name: sha(OUT / name) for name in
               ["pairs.json", "inputs.json", "references.json", "jobs.json"]}))
    save(OUT / "preparation_audit.json", dict(passed=True, independently_reconstructed_pairing=True,
         no_duplicate_request_text=True, jobs=3672, per_shard=[1836, 1836],
         protocol_sha256=sha(OUT / "protocol.json")))
    print("PREPARED 204 requests / 3672 jobs", flush=True)


def record_valid(record, job, protocol_hash):
    assert record["job"] == job and record["protocol_sha256"] == protocol_hash
    payload = {k: v for k, v in record.items() if k != "record_sha256"}
    assert digest(payload) == record["record_sha256"]
    assert 1 <= len(record["output_tokens"]) <= 256


def worker(shard):
    import fcntl
    import random
    import numpy as np
    import torch
    from logo193_bf16_runtime import Runtime193
    p = verify()
    lock = (OUT / f"worker{shard}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol_hash = sha(OUT / "protocol.json")
    inputs, jobs = read(OUT / "inputs.json"), read(OUT / "jobs.json")
    mine = [j for j in jobs if j["shard"] == shard]
    status_path = OUT / f"status{shard}.json"
    save(status_path, dict(stage="loading", completed=0, total=len(mine), updated_unix=time.time()))
    runtime = Runtime193()
    runtime.hook.remove()
    runtime.hidden = None
    runtime.tokenizer.padding_side = "left"
    assert runtime.model.generation_config.eos_token_id == 128001
    def state_hash(state):
        return hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()
    def generate(job):
        rid = job["request_id"]
        runtime.activate(job["indices"], job["weights"], fusion=False)
        runtime.check_activation(job["indices"], job["weights"])
        ids = runtime.ids(inputs[rid]["request"])
        random.seed(job["rng_seed"])
        np.random.seed(job["rng_seed"])
        torch.manual_seed(job["rng_seed"])
        torch.cuda.manual_seed_all(job["rng_seed"])
        cpu_start, cuda_start = torch.get_rng_state(), torch.cuda.get_rng_state()
        started = time.monotonic()
        with torch.inference_mode():
            output = runtime.model.generate(input_ids=ids, max_new_tokens=256, do_sample=True,
                temperature=.6, top_p=.9, top_k=50,
                pad_token_id=runtime.tokenizer.pad_token_id, stopping_criteria=None)
        torch.cuda.synchronize()
        tokens = output[0, ids.shape[1]:].cpu().tolist()
        assert torch.equal(cpu_start, torch.get_rng_state())
        runtime.check_activation(job["indices"], job["weights"])
        result = dict(job=job, protocol_sha256=protocol_hash, output_tokens=tokens,
            decoded=runtime.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            input_tokens=int(ids.shape[1]),
            input_ids_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
            cpu_rng_start_sha256=state_hash(cpu_start), cuda_rng_start_sha256=state_hash(cuda_start),
            cuda_rng_end_sha256=state_hash(torch.cuda.get_rng_state()),
            seconds=time.monotonic()-started, physical_gpu=os.environ["JEV_PHYSICAL_GPU"])
        result["record_sha256"] = digest(result)
        record_valid(result, job, protocol_hash)
        return result
    # Same reference jobs on both GPUs: replay and base restoration.
    reference = {j["method"]: j for j in jobs[:6]}
    pre = {}
    for method in ["base", "ab", "ac", "a", "b", "c", "base", "ab"]:
        result = generate(reference[method])
        if method in pre:
            assert pre[method]["output_tokens"] == result["output_tokens"], "Replay/base isolation mismatch"
        pre[method] = result
    # Verify every packed q/v factor exactly against original BF16 branch tensors.
    packing = {}
    for method in ["a", "ab", "ac"]:
        job = reference[method]
        runtime.activate(job["indices"], job["weights"], fusion=False)
        for key, layer in runtime.layers.items():
            original_a = runtime.pool.arrays[key + ".lora_A.weight"][job["indices"]]
            original_b = runtime.pool.arrays[key + ".lora_B.weight"][job["indices"]]
            expected_a = original_a.flatten(0, 1)
            expected_b = (original_b.float() * torch.tensor(job["weights"])[:, None, None]).bfloat16()
            expected_b = expected_b.permute(1, 0, 2).flatten(1)
            assert torch.equal(layer.A.cpu(), expected_a) and torch.equal(layer.B.cpu(), expected_b)
        packing[method] = len(runtime.layers)
    runtime.activate([])
    runtime.check_activation([], [])
    save(OUT / f"preflight{shard}.json", dict(passed=True, records=pre,
        packing_exact_modules=packing, base_restoration=True, repeat_generation=True,
        environment=dict(torch=torch.__version__, transformers=__import__("transformers").__version__,
            device=torch.cuda.get_device_name(0), generation_config=runtime.model.generation_config.to_dict()),
        protocol_sha256=protocol_hash))
    started = time.time()
    for pos, job in enumerate(mine):
        stop()
        target = OUT / "generations" / (job["job_id"] + ".json")
        if target.exists():
            record_valid(read(target), job, protocol_hash)
        else:
            save(target, generate(job))
        if (pos + 1) % 6 == 0:
            save(status_path, dict(stage="generating", completed=pos+1, total=len(mine),
                started_unix=started, updated_unix=time.time(), elapsed=time.time()-started))
            print(f"SHARD {shard} {pos+1}/{len(mine)}", flush=True)
    verify()
    save(OUT / f"done{shard}.json", dict(passed=True, jobs=len(mine), protocol_sha256=protocol_hash,
        output_sha256={j["job_id"]: sha(OUT / "generations" / (j["job_id"] + ".json")) for j in mine},
        memory=runtime.memory(), completed_unix=time.time()))
    save(status_path, dict(stage="complete", completed=len(mine), total=len(mine), updated_unix=time.time()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "worker"])
    ap.add_argument("--shard", type=int, choices=[0, 1])
    args = ap.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        try:
            worker(args.shard)
        except Exception:
            import traceback
            save(OUT / f"failure{args.shard}.json",
                 dict(traceback=traceback.format_exc(), updated_unix=time.time()))
            raise
