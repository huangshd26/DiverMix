"""Durable full20 supervisor: GPU0 native Choice, overlapping CPU DPP, GPU0 generation."""
import fcntl
import subprocess
import sys
import traceback
from flash12_t175_full20 import *

PREFIX = 'jev-flash12-t175-full20-v1-'


def docker(*args):
    return subprocess.check_output(['docker', *args], text=True, stderr=subprocess.STDOUT, timeout=90).strip()


def inspect(name):
    ids = docker('ps', '-a', '--filter', 'name=^/'+name+'$', '--format', '{{.ID}}')
    return json.loads(docker('inspect', name))[0] if ids else None


def gpu_idle():
    line = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    used, util = map(int, line.strip().split(','))
    if used >= 256 or util != 0:return False
    ids = docker('ps', '-q').split()
    for c in json.loads(docker('inspect', *ids)) if ids else []:
        for r in c['HostConfig'].get('DeviceRequests') or []:
            if r.get('Count') == -1 or any(x in ['0', 'GPU-2097f7cf-263f-0679-c305-b156fec2120f'] for x in r.get('DeviceIDs') or []):
                return False
    return True


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if '--launch' in sys.argv:
        lock = (OUT / 'launch.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'launch.json').exists():
            pid = read(OUT / 'launch.json')['pid']
            try:os.kill(pid, 0)
            except ProcessLookupError:pass
            else:raise RuntimeError('Existing full20 supervisor is alive')
        with (OUT / 'controller.log').open('ab', buffering=0) as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve())], cwd=ROOT, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atomic(OUT / 'launch.json', dict(pid=child.pid, started_unix=time.time()))
        print('LAUNCHED', child.pid); return
    lock = (OUT / 'controller.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = read(OUT / 'jobs.json') if (OUT / 'jobs.json').exists() else {}
    def status(stage):
        progress = {}
        for kind, path in [('choice', 'choice_status.json'), ('routing', 'routing_status.json'), ('generation', METHOD+'/status.json')]:
            if (OUT / path).exists():progress[kind] = read(OUT / path)
        atomic(OUT / 'controller_status.json', dict(stage=stage, pid=os.getpid(), only_GPU0=True,
               expected_formal_generations=55046, progress=progress, updated_unix=time.time()))
    def check(stage):
        c = inspect(PREFIX + stage)
        if c is None:return False
        if c['State']['Running']:return False
        assert c['State']['ExitCode'] == 0 and not c['State']['OOMKilled'], (stage, c['State'])
        j = jobs[stage]
        assert c['Id'] == j['id'] and c['Image'] == j['image']
        if stage in ['native', 'generation']:
            assert c['HostConfig']['DeviceRequests'][0]['DeviceIDs'] == ['0']
        else:assert not c['HostConfig'].get('DeviceRequests')
        j.update(passed=True, completed_unix=time.time()); atomic(OUT / 'jobs.json', jobs)
        return True
    def launch(stage):
        if inspect(PREFIX+stage) is not None:return
        p = read(OUT / 'protocol.json'); gpu = stage in ['native', 'generation']
        if gpu:
            idle_since = None
            while True:
                stop()
                if gpu_idle():idle_since = idle_since or time.monotonic()
                else:idle_since = None
                if idle_since and time.monotonic()-idle_since >= 20:break
                status('waiting_for_GPU0_'+stage); time.sleep(10)
        image = p['native_image'] if stage == 'native' else p['inference_image'] if gpu else p['analysis_image']
        args = ['run', '-d', '--name', PREFIX+stage, '--network', 'none', '--shm-size', '2g',
                '--user', f'{os.getuid()}:{os.getgid()}', '--cpus', '8', '--memory', '52g' if gpu else '24g',
                '--workdir', '/workspace', '--mount', f'type=bind,source={ROOT},target=/workspace,readonly',
                '--mount', f'type=bind,source={OUT},target=/workspace/reports/{OUT.name}',
                '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'PYTHONUNBUFFERED=1', '-e', 'HF_HUB_OFFLINE=1',
                '-e', 'TRANSFORMERS_OFFLINE=1', '-e', 'HF_HOME=/tmp/hf', '-e', 'TOKENIZERS_PARALLELISM=false',
                '-e', 'OMP_NUM_THREADS=2', '-e', 'OPENBLAS_NUM_THREADS=2', '-e', 'MKL_NUM_THREADS=2', '-e', 'MPLCONFIGDIR=/tmp/mpl']
        if gpu:args += ['--gpus', 'device=0', '-e', 'JEV_PHYSICAL_GPU=0']
        else:args += ['-e', 'CUDA_VISIBLE_DEVICES=']
        if stage == 'native':
            args += ['--tmpfs', '/model:rw,size=12g,mode=1777']
            tail = ['scripts/flash12_t175_full20_native.py']
        else:tail = ['scripts/flash12_t175_full20.py', stage]
        cid = docker(*(args+['--entrypoint', 'python', image]+tail))
        jobs[stage] = dict(id=cid, image=image, gpu=0 if gpu else None, started_unix=time.time())
        atomic(OUT / 'jobs.json', jobs)
    def wait(stage, concurrent=None):
        while True:
            stop()
            if concurrent and inspect(PREFIX+concurrent):check(concurrent)
            if check(stage):return
            status(stage); time.sleep(15)
    try:
        if (OUT / 'delivery_manifest.json').exists():return
        status('prepare'); prepare()
        if not (OUT / 'choice_audit.json').exists():
            launch('native')
        if not (OUT / 'routing_audit.json').exists():
            launch('routing')
        if inspect(PREFIX+'native'):wait('native', 'routing')
        if inspect(PREFIX+'routing'):wait('routing')
        assert read(OUT / 'choice_audit.json')['passed'] and read(OUT / 'routing_audit.json')['passed']
        # Exited native container releases GPU tensors before loading the generation model.
        if not (OUT / METHOD / 'done.json').exists():
            launch('generation'); wait('generation')
        if not (OUT / 'completion_audit.json').exists():
            launch('analyze'); wait('analyze')
        status('seal'); seal(); status('complete')
    except Exception as exc:
        # Fail closed; stop only this experiment's companion process, preserving committed records.
        for stage in ['native', 'routing', 'generation', 'analyze']:
            c = inspect(PREFIX+stage)
            if c and c['State']['Running']:docker('stop', '--time', '30', PREFIX+stage)
        atomic(OUT / 'failure.json', dict(error=str(exc), traceback=traceback.format_exc(), updated_unix=time.time()))
        status('failed'); raise


if __name__ == '__main__':
    main()
