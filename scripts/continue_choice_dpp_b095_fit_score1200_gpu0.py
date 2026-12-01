"""Own-container supervisor: GPU1 adaptation -> Score -> preflight -> full1200 -> audit."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/choice_dpp_b095_fit_score1200_gpu0_crn'
PREFIX = 'jev-choice-dpp-b095-fit-score1200-gpu0-'
SCRIPT = '/workspace/scripts/run_choice_dpp_b095_fit_score1200_gpu0.py'
METHOD = 'jev_choice_dpp_r16_e1_b095_fit_score_crn'


def read(path): return json.loads(path.read_text())
def save(path, value):
    temp = path.with_name(path.name+'.tmp'); temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n'); temp.replace(path)
def docker(*args): return subprocess.check_output(['docker', *args], text=True, timeout=90).strip()
def state(stage, **fields): save(OUT/'controller_status.json', dict(stage=stage, pid=os.getpid(), updated_unix=time.time(), **fields))
def stop():
    if (OUT/'stop_requested.json').exists(): raise RuntimeError('Own experiment stop requested')
def inspect(name):
    found = docker('ps', '-a', '--filter', 'name=^/'+name+'$', '--format', '{{.ID}}')
    return json.loads(docker('inspect', name))[0] if found else None
def gpu_free():
    values = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    if not any(int(v.split(',')[0]) == 0 and int(v.split(',')[1]) < 256 and int(v.split(',')[2]) == 0 for v in values.splitlines()): return False
    ids = docker('ps', '-q').split()
    if ids:
        for info in json.loads(docker('inspect', *ids)):
            for req in info['HostConfig'].get('DeviceRequests') or []:
                if req.get('Count') == -1 or '0' in (req.get('DeviceIDs') or []): return False
    return True


def container_step(stage, gpu=False):
    name = PREFIX+stage
    while True:
        stop(); info = inspect(name)
        if info is None:
            if gpu and not gpu_free(): state('waiting_for_gpu0', next_stage=stage); time.sleep(15); continue
            p = read(OUT/'protocol.json'); image = p['inference_image'] if gpu else p['analysis_image']
            args = ['run', '-d', '--name', name, '--network', 'none', '--shm-size', '2g',
                '--user', f'{os.getuid()}:{os.getgid()}', '-e', 'PYTHONUNBUFFERED=1', '-e', 'HF_HUB_OFFLINE=1',
                '-e', 'HF_HOME=/tmp/hf', '-e', 'TRANSFORMERS_OFFLINE=1', '-e', 'OMP_NUM_THREADS=2',
                '-e', 'OPENBLAS_NUM_THREADS=2', '-e', 'MKL_NUM_THREADS=2', '-e', 'PYTHONDONTWRITEBYTECODE=1',
                '-e', 'PYTHONPATH=', '-e', 'MPLCONFIGDIR=/tmp/mpl', '-v', f'{ROOT}:/workspace:ro',
                '-v', f'{OUT}:/workspace/reports/choice_dpp_b095_fit_score1200_gpu0_crn:rw',
                '-w', '/workspace', '--entrypoint', 'python']
            if gpu: args += ['--gpus', 'device=0']
            if stage in ['audit-routing', 'audit']:
                command = ['/workspace/scripts/audit_choice_dpp_b095_fit_score1200_gpu0.py']+(['--final'] if stage == 'audit' else [])
            else: command = [SCRIPT, stage]
            cid = docker(*args, image, *command)
            jobs = read(OUT/'jobs.json') if (OUT/'jobs.json').exists() else {}
            jobs[stage] = dict(container_id=cid, name=name, physical_gpu=0 if gpu else None, started_unix=time.time())
            save(OUT/'jobs.json', jobs); info = inspect(name)
        if info['State']['Running']:
            progress = read(OUT/METHOD/'status.json') if (OUT/METHOD/'status.json').exists() else {}
            state(stage, container=name, progress=progress); time.sleep(15); continue
        if info['State']['ExitCode'] != 0 or info['State'].get('OOMKilled'): raise RuntimeError(stage+' failed; inspect '+name)
        return


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--launch', action='store_true'); args = parser.parse_args()
    if args.launch:
        assert (OUT/'protocol.json').exists(); stop()
        env = {k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ['TOKEN','SECRET','API_KEY'])}
        with (OUT/'controller.log').open('a') as log:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve())], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, env=env)
        save(OUT/'launch.json', dict(pid=proc.pid, physical_gpu=0, started_unix=time.time()))
        print('LAUNCHED', proc.pid); return
    lock = (OUT/'controller.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        container_step('adapt', True)
        score_source = ROOT/'reports/choice_dpp_b095_fit_score1200_crn'
        while not (score_source/'host_score_passed.json').exists():
            stop()
            progress = read(score_source/'routing_status.json') if (score_source/'routing_status.json').exists() else {}
            if progress.get('errors'): raise RuntimeError('Score source failed; preserve cache and inspect original routing status')
            state('waiting_for_score_routing', progress=progress); time.sleep(15)
        container_step('import-routing'); container_step('audit-routing'); container_step('preflight', True)
        container_step('run', True); container_step('analyze'); container_step('audit')
        assert read(OUT/'summary.json')['complete'] and read(OUT/'completion_audit.json')['passed']
        assert read(OUT/'independent_completion_audit.json')['passed']
        state('complete', new_generations=1200, compared_records=13200, report='comparison/report.md')
    except Exception as exc:
        state('failed', error=str(exc), traceback=traceback.format_exc()); raise


if __name__ == '__main__': main()
