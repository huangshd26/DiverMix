"""Scheduling-only amendment: ignore proven sleep-only RAM weight keepers, never GPU jobs."""
import fcntl
import subprocess
import sys
from flash12_t175_full20 import *
import continue_flash12_t175_full20 as controller

KEEPERS = {
    '/jev-glide-9b-gpu0': '10db510439e2',
    '/jev-knowline-gen55-choice-gpu0': 'dafc83311a9f',
    '/jev-pplx-decider-flash-v13-native': '7e13e0aa5500',
}


def gpu_idle():
    line = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    used, util = map(int, line.strip().split(','))
    if used >= 256 or util != 0:return False
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    if any('GPU-2097f7cf-263f-0679-c305-b156fec2120f' in line for line in processes.splitlines()):return False
    ids = controller.docker('ps','-q').split()
    for c in json.loads(controller.docker('inspect',*ids)) if ids else []:
        requests = c['HostConfig'].get('DeviceRequests') or []
        relevant = any(r.get('Count') == -1 or any(x in ['0','GPU-2097f7cf-263f-0679-c305-b156fec2120f'] for x in r.get('DeviceIDs') or []) for r in requests)
        if not relevant:continue
        if c['Name'] not in KEEPERS or not c['Id'].startswith(KEEPERS[c['Name']]):return False
        # These exact containers have completed their GPU work and retain files in RAM only.
        top = controller.docker('top', c['Id'], '-eo', 'args').splitlines()[1:]
        if top != ['sleep infinity']:return False
    return True


def main():
    if '--launch' in sys.argv:
        lock=(OUT/'launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'launch.json').exists():
            pid=read(OUT/'launch.json')['pid']
            try:os.kill(pid,0)
            except ProcessLookupError:pass
            else:raise RuntimeError('Existing supervisor alive')
        assert not (OUT/'failure.json').exists()
        provenance=dict(version='GPU0-sleep-only-keepers-scheduling-v1', original_scientific_protocol_sha256=file_sha(OUT/'protocol.json'),
            original_controller_sha256=file_sha(ROOT/'scripts/continue_flash12_t175_full20.py'),
            wrapper_sha256=file_sha(Path(__file__)), ignored_sleep_only_container_ids=KEEPERS,
            GPU0_actual_free_and_no_compute_process_required=True, numerical_changes=False, other_containers_modified=False)
        atomic(OUT/'scheduler_amendment.json',provenance)
        with (OUT/'controller.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve())],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic(OUT/'launch.json',dict(pid=child.pid,started_unix=time.time(),scheduler_wrapper=str(Path(__file__).relative_to(ROOT))))
        print('LAUNCHED',child.pid);return
    controller.gpu_idle=gpu_idle
    controller.main()


if __name__=='__main__':main()
