"""Scheduling-only continuation with Docker-compatible PID/args keeper inspection."""
import fcntl
import subprocess
import sys
from flash12_t175_full20 import *
import continue_flash12_t175_full20 as controller
from continue_flash12_t175_full20_gpu0 import KEEPERS


def gpu_idle():
    line=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    used,util=map(int,line.strip().split(','))
    if used>=256 or util!=0:return False
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    if 'GPU-2097f7cf-263f-0679-c305-b156fec2120f' in apps:return False
    ids=controller.docker('ps','-q').split()
    for c in json.loads(controller.docker('inspect',*ids)) if ids else []:
        requests=c['HostConfig'].get('DeviceRequests') or []
        relevant=any(r.get('Count')==-1 or any(x in ['0','GPU-2097f7cf-263f-0679-c305-b156fec2120f'] for x in r.get('DeviceIDs') or []) for r in requests)
        if not relevant:continue
        if c['Name'] not in KEEPERS or not c['Id'].startswith(KEEPERS[c['Name']]):return False
        # Docker requires a PID column to map host processes into the container.
        top=controller.docker('top',c['Id'],'-eo','pid,args').splitlines()[1:]
        commands=[line.strip().split(None,1)[1] for line in top]
        if commands!=['sleep infinity']:return False
    return True


def main():
    if '--launch' in sys.argv:
        lock=(OUT/'launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pid=read(OUT/'launch.json')['pid']
        try:os.kill(pid,0)
        except ProcessLookupError:pass
        else:raise RuntimeError('Existing supervisor alive')
        archive=OUT/'scheduler_v1_failure';archive.mkdir(exist_ok=True)
        for n in ['launch.json','failure.json','controller_status.json','scheduler_amendment.json']:
            if (OUT/n).exists():shutil.copyfile(OUT/n,archive/n)
        atomic(OUT/'scheduler_amendment_v2.json',dict(version='GPU0-sleep-only-keepers-scheduling-v2',
            scientific_protocol_sha256=file_sha(OUT/'protocol.json'),
            original_controller_sha256=file_sha(ROOT/'scripts/continue_flash12_t175_full20.py'),
            wrapper_sha256=file_sha(Path(__file__)),ignored_sleep_only_container_ids=KEEPERS,
            actual_GPU0_free_and_no_compute_process_required=True,numerical_changes=False,
            previous_failure_before_any_container=True, Docker_top_includes_required_PID_column=True))
        assert gpu_idle(),'GPU0 currently occupied; leave existing work alone'
        if (OUT/'failure.json').exists():(OUT/'failure.json').unlink()
        with (OUT/'controller.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve())],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic(OUT/'launch.json',dict(pid=child.pid,started_unix=time.time(),scheduler_wrapper=str(Path(__file__).relative_to(ROOT))))
        print('LAUNCHED',child.pid);return
    controller.gpu_idle=gpu_idle
    controller.main()


if __name__=='__main__':main()
