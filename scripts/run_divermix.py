"""Run DiverMix on a new machine with a resumable Choice and generation run."""
import argparse
from contextlib import ExitStack, closing
from dataclasses import asdict
import json
import os
from pathlib import Path
import sqlite3
import sys

from divermix_assets import ASSETS, POOL, ROOT, asset_groups, pool_geometry
from jev_semantic_router import atomic, digest, file_sha
from run_jev_frozen_full20_v3 import choose_and_weight

JEV_MODEL = "typesafe/jev-1.14-20261014"
FLASH_NATIVE_TEMP = 1.5539092221462472


def read_jobs(path):
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for position, line in enumerate(stream, 1):
            row = json.loads(line)
            request_id, request = row["request_id"], row["request"]
            if not isinstance(request_id, str) or not request_id or request_id in seen:
                raise ValueError(f"Invalid or duplicate request_id at line {position}")
            if not isinstance(request, str) or not request.strip():
                raise ValueError(f"Empty or invalid request at line {position}")
            seen.add(request_id)
            yield row
    if not seen:
        raise ValueError("Input contains no requests")


def flash_backend(mode, path):
    import torch
    from flash12_temperature_experiment_v3 import calibrate

    if mode == "flash-fla":
        required = {"FLA_TRIL_PRECISION": "ieee", "FLA_DISABLE_BACKEND_DISPATCH": "1"}
        for name, value in required.items():
            if os.environ.setdefault(name, value) != value:
                raise ValueError(f"{name} must be {value}")
    sys.path.insert(0, str(path / "source/src"))
    from pplx_decider import Decider

    device = cuda_device(torch)
    model = Decider.from_pretrained(str(path), device=device, fast=False,
                                    max_length=65536, cpu_threads=8)
    adapter = None
    if mode == "flash-fla":
        sys.path.insert(0, str(ROOT))
        from deploy.pplx_fla_only_v1.adapter import install
        adapter = install()

    def choice(request, question):
        payload = {"state": {"request": request}, "questions": question}
        chunks = model.encoder.plan(payload, 65536)
        if len(chunks) != 1:
            raise ValueError("Full, single-chunk Choice exceeds Flash context")
        before = adapter.calls if adapter else 0
        with torch.inference_mode():
            logits = model.reference_logits(chunks)[0][0]
        if adapter and adapter.calls - before != 24:
            raise RuntimeError("Unexpected FLA dispatch count")
        response = model._respond(payload, {"order": logits}, chunks, FLASH_NATIVE_TEMP)
        return calibrate(response["answers"]["order"]["probabilities"], 1.75)
    return choice


def jev_backend(stack, directory, path):
    from jev_semantic_backend import ContextBudget, JevBackend
    from typesafe_sdk import RetryPolicy, TypeSafeClient

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY in your environment")
    client = stack.enter_context(TypeSafeClient(
        api_key=key, base_url="https://openrouter.ai/api", model="typesafe/jev-1.14",
        timeout=90, retry=RetryPolicy(max_retries=0),
    ))
    budget = ContextBudget(path / "tokenizer.json")

    def choice(request, question):
        key_hash = digest(request)
        backend = JevBackend(client, directory / key_hash, {"model": JEV_MODEL},
                             budget, secret=key)
        backend.actual_model = JEV_MODEL
        return backend.ask({"request": request}, question, "choice_whole_pool")["order"]["probabilities"]
    return choice


def cuda_device(torch):
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Expose exactly one BF16-capable GPU with CUDA_VISIBLE_DEVICES")
    return "cuda"


def open_run(directory, input_path, mode, question, db):
    profile = ROOT / "configs/jev_choice_dpp_kernel_tw075_v1.json"
    identity = dict(version=1, input_sha256=file_sha(input_path), choice_backend=mode,
                    profile_sha256=file_sha(profile), assets_sha256=file_sha(ASSETS),
                    registry_sha256=file_sha(POOL / "adapter_registry.json"),
                    kernel_sha256=file_sha(POOL / "parameter_kernel.npy"),
                    question_sha256=digest(question),
                    source_sha256={name: file_sha(ROOT / "scripts" / name) for name in (
                        "run_divermix.py", "run_jev_frozen_full20_v3.py", "flash12_temperature_experiment_v3.py",
                        "parameter_dpp.py", "parameter_dpp_quality_floor.py", "parameter_dpp_refinement.py",
                        "choice_kernel_weights.py", "kernel_weight_temperature.py",
                        "divermix_registry_inference.py", "logo_bf16_runtime.py",
                    )})
    db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, data TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS routes (key TEXT PRIMARY KEY, data TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS generations (key TEXT PRIMARY KEY, data TEXT NOT NULL)")
    pin(db, "routing", identity)
    atomic(directory / "protocol.json", identity)


def fetch(db, table, key):
    row = db.execute(f"SELECT data FROM {table} WHERE key = ?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def store(db, table, key, value):
    with db:
        db.execute(f"INSERT INTO {table} (key, data) VALUES (?, ?)",
                   (key, json.dumps(value, ensure_ascii=False, allow_nan=False)))


def pin(db, key, value):
    saved = fetch(db, "metadata", key)
    if saved is None:
        store(db, "metadata", key, value)
    elif saved != value:
        raise ValueError("Run inputs, code or settings changed. Use a new --run directory.")


def route_jobs(db, args, stack, ids, kernel, question):
    groups = asset_groups()
    choice = None
    count = 0
    for count, row in enumerate(read_jobs(args.input), 1):
        request = row["request"]
        key = digest(request)
        if fetch(db, "routes", key) is not None:
            continue
        if choice is None:
            if args.backend == "jev":
                choice = jev_backend(stack, args.run / "jev_cache", ROOT / groups["llama"]["directory"])
            else:
                choice = flash_backend(args.backend, ROOT / groups["flash"]["directory"])
        probabilities = choice(request, question)
        if args.backend == "jev":
            mix = choose_and_weight(probabilities, kernel, ids)
        else:
            from flash12_temperature_experiment_v3 import route
            mix = route(probabilities, kernel, ids)["mixture"]
        store(db, "routes", key, dict(probabilities=probabilities, indices=mix["indices"],
                                     expert_ids=mix["expert_ids"], weights=mix["weights"]))
        if count % 50 == 0:
            print(f"Choice and routing: {count} requests", flush=True)
    print(f"Choice and routing complete: {count} requests")


def load_generator(stack):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from divermix_adapter_registry import AdapterRegistry
    from divermix_registry_inference import RegistryGenerator

    device = cuda_device(torch)
    path = ROOT / asset_groups()["llama"]["directory"]
    registry = AdapterRegistry.from_frozen_pool()
    stack.callback(registry.close)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                                                 local_files_only=True, device_map={"": device})
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return registry.snapshot(), RegistryGenerator(model, tokenizer)


def generate_jobs(db, args, stack):
    import torch
    from divermix_registry_inference import Route
    from jev_replaced20_scoring import score

    pin(db, "generation", {"seed": args.seed, "greedy": args.greedy})
    pool = generator = None
    count = 0
    for count, row in enumerate(read_jobs(args.input), 1):
        request_id, request = row["request_id"], row["request"]
        if fetch(db, "generations", request_id) is not None:
            continue
        cached = fetch(db, "routes", digest(request))
        if cached is None:
            raise ValueError(f"Missing route for {request_id}. Finish the route phase first.")
        if generator is None:
            pool, generator = load_generator(stack)
        route = Route(pool.pool_version, tuple(cached["expert_ids"]), tuple(cached["indices"]),
                      tuple(cached["weights"]))
        # Each request receives a stable random stream on resume or another machine.
        seed = int(digest([args.seed, request_id])[:15], 16)
        torch.manual_seed(seed)
        text = generator.generate(request, pool, route, do_sample=not args.greedy)
        result = dict(request_id=request_id, prediction=text, seed=seed, route=asdict(route))
        if "task" in row and "completion" in row:
            result.update(task=row["task"], family=row.get("family", row["task"]),
                          score=score(text, row["completion"], row["task"]))
        store(db, "generations", request_id, result)
        if count % 50 == 0:
            print(f"Generation: {count} requests", flush=True)
    print(f"Generation complete: {count} requests")


def export_results(db, args):
    from collections import defaultdict
    from statistics import mean
    from tempfile import NamedTemporaryFile

    by_task = defaultdict(list)
    families = defaultdict(list)
    count = 0
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.run, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for row in read_jobs(args.input):
                request_id = row["request_id"]
                result = fetch(db, "generations", request_id)
                if result is None:
                    raise ValueError(f"Missing generation for {request_id}")
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                if "score" in result:
                    by_task[(result["family"], result["task"])].append(result["score"]["primary"])
                count += 1
            stream.close()
            temporary.replace(args.run / "predictions.jsonl")
        finally:
            temporary.unlink(missing_ok=True)
    for (family, _), values in by_task.items():
        families[family].append(mean(values))
    family_scores = {name: mean(values) for name, values in families.items()}
    summary = dict(requests=count, scored=sum(map(len, by_task.values())), family_em=family_scores)
    if family_scores:
        summary["macro_em"] = mean(family_scores.values())
    atomic(args.run / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


def smoke(ids, kernel):
    import numpy as np

    p = dict.fromkeys(ids, 0.0)
    p[ids[0]], p[ids[1]] = 0.75, 0.25
    mixture = choose_and_weight(p, kernel, ids)
    if not mixture["indices"] or not set(mixture["indices"]) <= {0, 1}:
        raise ValueError("Unexpected synthetic Choice support")
    if not np.isclose(sum(mixture["weights"]), 1.0) or not min(mixture["weights"]) > 0:
        raise ValueError("Invalid mixture weights")
    print(json.dumps(dict(pool=len(ids), selected=mixture["expert_ids"], weights=mixture["weights"])))


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke")
    for name in ("route", "generate", "export"):
        sub = commands.add_parser(name)
        sub.add_argument("--input", type=Path, required=True)
        sub.add_argument("--run", type=Path, required=True)
        sub.add_argument("--backend", choices=("flash-fla", "flash-native", "jev"), required=True)
        if name == "generate":
            sub.add_argument("--seed", type=int, default=0)
            sub.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    ids, kernel, question = pool_geometry()
    if args.command == "smoke":
        smoke(ids, kernel)
        return
    args.run.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((args.run / "run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = stack.enter_context(closing(sqlite3.connect(args.run / "run.sqlite3")))
        open_run(args.run, args.input, args.backend, question, db)
        if args.command == "route":
            route_jobs(db, args, stack, ids, kernel, question)
        elif args.command == "generate":
            generate_jobs(db, args, stack)
        else:
            export_results(db, args)


if __name__ == "__main__":
    main()
