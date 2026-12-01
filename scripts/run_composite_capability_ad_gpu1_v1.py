"""Run just the D arm on physical GPU 1, keeping the V2 request cohorts."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import re
import time
import traceback

import run_composite_capability_ad_v1 as matched
import queue_composite_capability_v2 as gpu_check
from run_composite_capability_ad_v1 import ROOT, original, read, save, sha


OUT = ROOT / "reports/composite_capability_ad_gpu1_v1"
PREVIOUS = matched.OUT
PHYSICAL_GPU = 1
NAME = "jev-composite-capability-ad-gpu1-v1"
original_audit = matched.audit_row


def setup():
    matched.OUT = OUT
    matched.audit_row = audit


def audit(row, item, tokenizer, cohort, protocol_hash, expected_hash=None):
    if protocol_hash == sha(OUT / "protocol.json"):
        assert row["v2_cohort"] == cohort
        cohort = PHYSICAL_GPU
    return original_audit(row, item, tokenizer, cohort, protocol_hash, expected_hash)


def prepare():
    setup()
    target = OUT / "protocol.json"
    if target.exists():
        matched.verify()
        return
    assert read(PREVIOUS / "queue_status.json")["stage"] == "stopped_before_launch"
    assert not (PREVIOUS / "launch.json").exists()
    protocol = read(PREVIOUS / "protocol.json")
    source = Path(__file__).resolve()
    protocol["files"][str(source.relative_to(ROOT))] = sha(source)
    protocol["files"][str((PREVIOUS / "protocol.json").relative_to(ROOT))] = sha(PREVIOUS / "protocol.json")
    protocol["execution"] = {
        "physical_gpu": PHYSICAL_GPU,
        "scope": "Generate A+D (or the predeclared A+D_rel fallback) only. Screen E and save its selection, "
                 "but do not generate A+E in this run.",
        "cohorts": "New records all have gpu=1. Old gpu1/gpu2 file suffixes identify V2 request cohorts only. "
                   "Exact A+B token replays and RNG checks on both V2 cohorts gate reuse.",
    }
    save(target, protocol)
    matched.verify()


def launch():
    prepare()
    protocol = matched.verify()
    with (OUT / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (OUT / "launch.json").exists(), "Run already launched"
        assert not gpu_check.command("docker", "ps", "-a", "--filter", f"name=^/{NAME}$", "-q")
        gpu_check.GPUS = (PHYSICAL_GPU,)
        for iteration in range(2):
            states = gpu_check.snapshot()
            if not states[PHYSICAL_GPU]["idle"]:
                raise RuntimeError(f"GPU 1 is not idle: {states[PHYSICAL_GPU]}")
            if iteration == 0:
                time.sleep(2)
        args = ["docker", "run", "-d", "--name", NAME, "--network", "none", "--shm-size", "2g",
                "--cpus", "4", "--user", f"{os.getuid()}:{os.getgid()}", "--gpus", "device=1"]
        for key, value in {
            "JEV_PHYSICAL_GPU": "1", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HOME": "/tmp/hf",
            "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2",
        }.items():
            args.extend(["-e", f"{key}={value}"])
        args.extend(["-v", f"{ROOT}:/workspace:ro", "-v", f"{OUT}:/workspace/reports/{OUT.name}:rw",
                     "-w", "/workspace", "--entrypoint", "python", protocol["inference_image"],
                     "scripts/run_composite_capability_ad_gpu1_v1.py", "worker"])
        cid = gpu_check.command(*args)
        save(OUT / "launch.json", {"id": cid, "name": NAME, "gpu": PHYSICAL_GPU,
                                   "time_unix": time.time(), "idle_preflight": states})
        print(cid, flush=True)


def worker():
    import torch
    from logo193_bf16_runtime import Runtime193

    setup()
    protocol = matched.verify()
    protocol_hash = sha(OUT / "protocol.json")
    assert os.environ["JEV_PHYSICAL_GPU"] == "1" and torch.cuda.device_count() == 1
    status_path = OUT / "status_gpu1.json"

    def status(stage, **stats):
        save(status_path, dict(stage=stage, gpu=PHYSICAL_GPU, updated_unix=time.time(), **stats))

    with (OUT / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status("loading")
        runtime = Runtime193()
        runtime.hook.remove()
        runtime.hidden = None
        tokenizer = runtime.tokenizer
        generate = matched.make_generate(runtime, protocol, PHYSICAL_GPU)
        tests = read(original.OUT / "test.json")
        references = {}
        for cohort in (1, 2):
            for row in read(original.OUT / f"composite_gpu{cohort}.json"):
                if row["mode"] == "A+B":
                    key = row["id"], row["seed"]
                    assert key not in references and row["gpu"] == cohort
                    references[key] = row

        def encode(item):
            tensor = tokenizer(item["prompt"], return_tensors="pt", truncation=False).input_ids
            assert 1 <= tensor.shape[1] <= 2048
            return tensor.cuda(), hashlib.sha256(tensor.numpy().tobytes()).hexdigest()

        def check_pair(row, reference):
            for field in ("rng_start", "rng_seed", "input_ids_sha256", "n_input"):
                assert row[field] == reference[field], (row["id"], row["seed"], field)

        status("replaying_paired_baselines")
        replays = {1: 0, 2: 0}
        for item in tests[:4]:
            for seed in protocol["generation"]["seeds"]:
                reference = references[item["id"], seed]
                replay = generate(item, reference["indices"], reference["mode"], seed, *encode(item))
                check_pair(replay, reference)
                assert replay["tokens"] == reference["tokens"], (item["id"], seed, reference["gpu"])
                replays[reference["gpu"]] += 1
        save(OUT / "preflight_gpu1.json", {"passed": True, "physical_gpu": PHYSICAL_GPU,
                                         "exact_v2_token_replays_by_original_gpu": replays})

        def stage(name, items, arms, seeds):
            results = {1: [], 2: []}
            keys = {(mode, seed) for mode in arms for seed in seeds}
            for index, item in enumerate(items):
                if (OUT / "stop_requested.json").exists():
                    raise RuntimeError("Experiment stop requested")
                cohort = index % 2 + 1
                path = OUT / name / f"{item['id']}.json"
                if path.exists():
                    rows = read(path)
                else:
                    ids, input_hash = encode(item) if keys else (None, None)
                    rows = [
                        dict(generate(item, indices, mode, seed, ids, input_hash), v2_cohort=cohort)
                        for seed in seeds for mode, indices in arms.items()
                    ]
                assert len(rows) == len(keys) and {(row["mode"], row["seed"]) for row in rows} == keys
                for row in rows:
                    assert row["gpu"] == PHYSICAL_GPU and row["v2_cohort"] == cohort
                    assert row["id"] == item["id"] and row["protocol_hash"] == protocol_hash
                    assert row["indices"] == arms[row["mode"]]
                    if name == "composite":
                        check_pair(row, references[item["id"], row["seed"]])
                if not path.exists():
                    save(path, rows)
                results[cohort].extend(rows)
                status(name, requests_done=index + 1, requests_total=len(items),
                       generations_done=(index + 1) * len(keys), generations_total=len(items) * len(keys))
            for cohort, rows in results.items():
                save(OUT / f"{name}_gpu{cohort}.json", rows)

        stage("calibration", read(original.OUT / "calibration.json"),
              {mode: [int(mode)] for mode in protocol["new_calibration_modes"]}, [0])
        status("selecting_D")
        matched.select(protocol, tokenizer)
        selection_path = OUT / "selection.json"
        selection = read(selection_path)
        if "E" in selection["roles"]:
            selection["deferred_E"] = {
                "role": selection["roles"].pop("E"),
                "arm": selection["arms"].pop("A+E"),
                "detail": selection["details"].pop("E"),
            }
        save(selection_path, selection)
        stage("composite", tests, selection["arms"], protocol["generation"]["seeds"])
        status("auditing")
        matched.analyze(protocol, selection, tokenizer)
        report_path = OUT / "report.md"
        report = report_path.read_text()
        report = re.sub(r"没有通过双目标能力匹配的 E；不能把 D 与 B 的差异归为几何收益。",
                        "本轮只补跑 D，未生成 A+E，不能把 D 与 B 的差异归为几何收益。", report)
        report_path.write_text(report)
        result_path = OUT / "completion_audit.json"
        result = read(result_path)
        save(result_path, dict(result, physical_gpu=PHYSICAL_GPU,
                               e_generation_deferred=True, exact_token_replays_by_cohort=replays))
        status("complete", generated_arms=list(selection["arms"]), strict_D_selected="D" in selection["roles"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "launch", "worker"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "launch":
        launch()
    else:
        try:
            worker()
        except Exception:
            save(OUT / "failure_gpu1.json", {"traceback": traceback.format_exc()})
            raise
