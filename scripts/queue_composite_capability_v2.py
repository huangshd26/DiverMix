"""Wait for GPUs 1 and 2, then start the frozen composite experiment once."""

import fcntl
import json
import os
import subprocess
import sys
import time

from run_composite_capability_v2 import OUT, ROOT, read, save, verify


GPUS = (1, 2)
KEEPER_PREFIX = "7e13e0aa5500"


def command(*args):
    return subprocess.check_output(args, text=True, timeout=90).strip()


def inspect(*ids):
    return json.loads(command("docker", "inspect", *ids))


def snapshot():
    rows = command("nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                   "--format=csv,noheader,nounits").splitlines()
    processes = set(command("nvidia-smi", "--query-compute-apps=gpu_uuid",
                            "--format=csv,noheader").splitlines())
    states = {}
    for line in rows:
        index, uuid, memory, utilization = [field.strip() for field in line.split(",")]
        if int(index) not in GPUS:
            continue
        states[int(index)] = dict(uuid=uuid, used_mib=int(memory), utilization=int(utilization),
                                  idle=int(memory) < 256 and int(utilization) == 0 and uuid not in processes)
    assert set(states) == set(GPUS)
    if not all(row["idle"] for row in states.values()):
        return states
    running = command("docker", "ps", "-q").split()
    for container in inspect(*running) if running else []:
        requests = container["HostConfig"].get("DeviceRequests") or []
        if not requests:
            continue
        if container["Id"].startswith(KEEPER_PREFIX):
            lines = command("docker", "top", container["Id"], "-eo", "pid,comm,args").splitlines()[1:]
            if len(lines) == 1 and lines[0].split()[1:] == ["sleep", "sleep", "infinity"]:
                continue
        for request in requests:
            devices = set(request.get("DeviceIDs") or [])
            for gpu, state in states.items():
                if request.get("Count") == -1 or devices & {str(gpu), state["uuid"]}:
                    state["idle"] = False
                    state["reserved_by"] = container["Name"]
    return states


def launch_worker(gpu, protocol, launched):
    name = f"jev-composite-capability-v2-gpu{gpu}"
    assert not command("docker", "ps", "-a", "--filter", "name=^/" + name + "$", "--format", "{{.ID}}")
    args = ["docker", "run", "-d", "--name", name, "--network", "none", "--shm-size", "2g",
            "--cpus", "4", "--user", f"{os.getuid()}:{os.getgid()}", "--gpus", f"device={gpu}"]
    for key, value in {
        "JEV_PHYSICAL_GPU": str(gpu), "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HOME": "/tmp/hf",
        "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2",
    }.items():
        args.extend(["-e", f"{key}={value}"])
    args.extend(["-v", f"{ROOT}:/workspace:ro", "-v", f"{OUT}:/workspace/reports/{OUT.name}:rw",
                 "-w", "/workspace", "--entrypoint", "python", protocol["inference_image"],
                 "scripts/run_composite_capability_v2.py", "worker", "--shard", str(gpu - 1)])
    cid = command(*args)
    launched.append(dict(id=cid, name=name, gpu=gpu, time_unix=time.time()))
    save(OUT / "launch.json", launched)


def status(stage, **fields):
    save(OUT / "queue_status.json", dict(stage=stage, pid=os.getpid(), updated_unix=time.time(), **fields))


def run():
    lock = (OUT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    proton = verify()
    launched = read(OUT / "launch.json") if (OUT / "launch.json").exists() else []
    consecutive = 0
    while not launched:
        if (OUT / "stop_requested.json").exists():
            status("stopped_before_launch")
            return
        states = snapshot()
        consecutive = consecutive + 1 if all(g["idle"] for g in states.values()) else 0
        status("waiting_for_idle_gpus", gpus=states, consecutive_idle_checks=consecutive)
        if consecutive >= 2:
            for gpu in GPUS:
                launch_worker(gpu, proton, launched)
            break
        time.sleep(15)
    assert len(launched) == 2, "Partial launch requires checking the existing worker"
    while True:
        states = [container["State"] for container in inspect(*(r["id"] for r in launched))]
        for row, state in zip(launched, states):
            if not state["Running"] and state["ExitCode"] != 0:
                raise RuntimeError(f"{row['name']} exited with {state['ExitCode']}")
        progress = {str(gpu): read(OUT / f"status_gpu{gpu}.json") for gpu in GPUS
                    if (OUT / f"status_gpu{gpu}.json").exists()}
        if all(not state["Running"] for state in states):
            if (OUT / "completion_audit.json").exists():
                assert read(OUT / "completion_audit.json")["passed"]
                status("complete", workers=progress)
            else:
                assert read(OUT / "selection.json")["status"] == "no qualified triplet"
                status("no_qualified_triplet", workers=progress)
            return
        status("running", workers=progress)
        time.sleep(15)


if __name__ == "__main__":
    if "--launch" in sys.argv:
        with (OUT / "queue.log").open("a") as log:
            proc = subprocess.Popen([sys.executable, __file__], cwd=ROOT, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=log, start_new_session=True)
        save(OUT / "queue_launch.json", {"pid": proc.pid, "started_unix": time.time()})
        print("Queue PID", proc.pid, flush=True)
    else:
        try:
            run()
        except Exception:
            import traceback
            status("failed", traceback=traceback.format_exc())
            raise
